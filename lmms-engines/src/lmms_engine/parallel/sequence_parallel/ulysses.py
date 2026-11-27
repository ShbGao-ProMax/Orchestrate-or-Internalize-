# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, List, Optional

import torch
import torch.distributed as dist
from loguru import logger
from torch import Tensor
from torch.distributed import ProcessGroup

_ULYSSES_SEQUENCE_PARALLEL_GROUP = None


def set_ulysses_sequence_parallel_group(group: dist.ProcessGroup):
    global _ULYSSES_SEQUENCE_PARALLEL_GROUP
    _ULYSSES_SEQUENCE_PARALLEL_GROUP = group


def get_ulysses_sequence_parallel_group() -> Optional[dist.ProcessGroup]:
    global _ULYSSES_SEQUENCE_PARALLEL_GROUP
    return _ULYSSES_SEQUENCE_PARALLEL_GROUP


def get_ulysses_sequence_parallel_world_size(group: ProcessGroup = None) -> int:
    group = get_ulysses_sequence_parallel_group() if group is None else group
    return dist.get_world_size(group) if group else 1


def get_ulysses_sequence_parallel_rank(group: ProcessGroup = None) -> int:
    group = get_ulysses_sequence_parallel_group() if group is None else group
    return dist.get_rank(group) if group else 0


def patch_vlm_for_ulysses_input_slicing(model_class: type):

    def _create_ulysses_wrapped_decoder_forward(original_forward):
        def ulysses_wrapped_decoder_forward(self, *args, **kwargs):
            inputs_embeds = kwargs.get("inputs_embeds")
            call_kwargs = kwargs.copy()

            current_ulysses_sp_size = get_ulysses_sequence_parallel_world_size()

            slice_now = (
                inputs_embeds is not None
                and current_ulysses_sp_size > 1
                and getattr(self, "_needs_initial_slice", True)
            )
            if slice_now:
                slice_dim = 1 if inputs_embeds.dim() == 3 else 0
                call_kwargs["inputs_embeds"] = slice_input_tensor(inputs_embeds, dim=slice_dim, padding=True)
                self._needs_initial_slice = False
            try:
                return original_forward(self, *args, **call_kwargs)
            finally:
                if slice_now:
                    self._needs_initial_slice = True

        return ulysses_wrapped_decoder_forward

    original_forward = model_class.forward
    wrapped_forward = _create_ulysses_wrapped_decoder_forward(original_forward)
    model_class.forward = wrapped_forward
    logger.info(f"Monkey patch {model_class.__name__}.forward for Ulysses SP input slicing.")


def gather_seq_scatter_heads(
    x: Tensor,
    seq_dim: int,
    head_dim: int,
    unpadded_dim_size: int = 0,
    group: ProcessGroup = None,
) -> Tensor:
    group = get_ulysses_sequence_parallel_group() if group is None else group
    if not group:
        return x
    sp_world = get_ulysses_sequence_parallel_world_size(group)
    x = SeqAllToAll.apply(group, x, head_dim, seq_dim)
    if unpadded_dim_size and unpadded_dim_size % sp_world != 0:
        padding_size = x.size(seq_dim) - unpadded_dim_size
        x = _unpad_tensor(x, seq_dim, padding_size)
    return x


def gather_heads_scatter_seq(x: Tensor, head_dim: int, seq_dim: int, group: ProcessGroup = None) -> Tensor:
    group = get_ulysses_sequence_parallel_group() if group is None else group
    if not group:
        return x
    dim_size = x.size(seq_dim)
    sp_world = get_ulysses_sequence_parallel_world_size(group)
    if dim_size % sp_world != 0:
        padding_size = sp_world - (dim_size % sp_world)
        x = _pad_tensor(x, seq_dim, padding_size)
    return SeqAllToAll.apply(group, x, seq_dim, head_dim, False)


def _pad_tensor(x: Tensor, dim: int, padding_size: int) -> Tensor:
    shape = list(x.shape)
    shape[dim] = padding_size
    pad = torch.zeros(shape, dtype=x.dtype, device=x.device)
    return torch.cat([x, pad], dim=dim)


def _unpad_tensor(x: Tensor, dim: int, padding_size: int) -> Tensor:
    slc = [slice(None)] * len(x.shape)
    slc[dim] = slice(0, -padding_size)
    slc = tuple(slc)
    return x[slc]


def slice_input_tensor(x: Tensor, dim: int, padding: bool = True, group: ProcessGroup = None) -> Tensor:
    group = get_ulysses_sequence_parallel_group() if group is None else group
    sp_world_size = dist.get_world_size(group)
    sp_rank = get_ulysses_sequence_parallel_rank()
    dim_size = x.size(dim)
    if padding and dim_size % sp_world_size:
        padding_size = sp_world_size - (dim_size % sp_world_size)
        x = _pad_tensor(x, dim, padding_size)
    parts = x.size(dim) // sp_world_size
    slc = [slice(None)] * len(x.shape)
    slc[dim] = slice(sp_rank * parts, (sp_rank + 1) * parts)
    slc = tuple(slc)
    return x[slc].contiguous()


def all_to_all_tensor(
    local_input: Tensor,
    scatter_dim: int,
    gather_dim: int,
    group: Optional[dist.ProcessGroup] = None,
    async_op: bool = False,
):
    group = get_ulysses_sequence_parallel_group() if group is None else group
    seq_world_size = dist.get_world_size(group)
    input_list = [t.contiguous() for t in torch.tensor_split(local_input, seq_world_size, scatter_dim)]
    output_list = [torch.empty_like(input_list[0]) for _ in range(seq_world_size)]
    comm = dist.all_to_all(output_list, input_list, group=group, async_op=async_op)
    if async_op:

        def wait():
            comm.wait()
            return torch.cat(output_list, dim=gather_dim).contiguous()

        return wait
    return torch.cat(output_list, dim=gather_dim).contiguous()


def all_gather_tensor(
    local_tensor: Tensor,
    group: Optional[dist.ProcessGroup] = None,
    async_op: bool = False,
):
    group = get_ulysses_sequence_parallel_group() if group is None else group
    sp_world_size = dist.get_world_size(group=group)
    output_shape = list(local_tensor.shape)
    output_shape[0] = output_shape[0] * sp_world_size
    output = torch.empty(output_shape, dtype=local_tensor.dtype, device=local_tensor.device)
    dist.all_gather_into_tensor(output, local_tensor, group=group, async_op=async_op)
    return output


class SeqAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        local_input: Tensor,
        scatter_dim: int,
        gather_dim: int,
        async_op: bool = False,
    ) -> Tensor:
        ctx.group = group
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        ctx.async_op = async_op
        return all_to_all_tensor(local_input, scatter_dim, gather_dim, group, async_op)

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> tuple[None, Tensor, None, None]:
        input_t = torch.cat(grad_output[1:], dim=ctx.gather_dim).contiguous() if ctx.async_op else grad_output[0]
        return (
            None,
            all_to_all_tensor(input_t, ctx.gather_dim, ctx.scatter_dim, ctx.group, False),
            None,
            None,
            None,
            None,
        )


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        local_tensor: Tensor,
        gather_dim: int,
        grad_scaler: bool = True,
        async_op=False,
    ) -> Tensor:
        ctx.group = group
        ctx.gather_dim = gather_dim
        ctx.grad_scaler = grad_scaler
        ctx.async_op = async_op

        sp_world_size = dist.get_world_size(group=group)
        ctx.sp_world_size = sp_world_size

        sp_rank = dist.get_rank(group=group)
        ctx.sp_rank = sp_rank

        local_shape = list(local_tensor.size())
        split_size = local_shape[0]
        part_size = local_shape[gather_dim]
        ctx.part_size = part_size

        output = all_gather_tensor(local_tensor, group, async_op)
        return torch.cat(output.split(split_size, dim=0), dim=gather_dim)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Any:
        if ctx.grad_scaler:
            grad_output = grad_output * ctx.sp_world_size
        return (
            None,
            grad_output.split(ctx.part_size, dim=ctx.gather_dim)[ctx.sp_rank].contiguous(),
            None,
            None,
            None,
            None,
        )


def gather_outpus_and_unpad(*args, **kwargs):
    raise RuntimeError(
        "please use verl.utils.ulysses.gather_outputs_and_unpad instead of verl.utils.ulysses.gather_outpus_and_unpad"
    )


def gather_outputs_and_unpad(
    x: Tensor,
    gather_dim: int,
    unpad_dim: int = None,
    padding_size: int = 0,
    grad_scaler: bool = True,
    group: Optional[dist.ProcessGroup] = None,
):
    group = get_ulysses_sequence_parallel_group() if group is None else group
    if group is None:
        return x
    x = Gather.apply(group, x, gather_dim, grad_scaler)
    if unpad_dim is not None:
        assert isinstance(padding_size, int), "padding size is not given or is not an integer"
        if padding_size == 0:
            return x
        x = _unpad_tensor(x, unpad_dim, padding_size)
    return x


def pad_to_max_across_ranks(
    x: Tensor,
    dim: int = 0,
    group: Optional[dist.ProcessGroup] = None,
) -> tuple[Tensor, int]:
    group = get_ulysses_sequence_parallel_group() if group is None else group
    if group is None:
        return x, 0

    sp_size = dist.get_world_size(group)

    local_size = x.size(dim)

    local_size_tensor = torch.tensor([local_size], device=x.device, dtype=torch.long)
    all_sizes = [torch.zeros(1, device=x.device, dtype=torch.long) for _ in range(sp_size)]
    dist.all_gather(all_sizes, local_size_tensor, group=group)
    all_sizes = torch.cat(all_sizes)
    max_size = all_sizes.max().item()

    total_padding = (max_size * sp_size) - all_sizes.sum().item()

    pad_amount = max_size - local_size
    if pad_amount > 0:
        pad_config = [0] * (2 * x.ndim)
        pad_idx = 2 * (x.ndim - 1 - dim) + 1
        pad_config[pad_idx] = pad_amount
        x = torch.nn.functional.pad(x, pad_config, value=0.0)

    return x, total_padding


def ulysses_pad(
    input_ids_rmpad: torch.Tensor,
    position_ids_rmpad: Optional[torch.Tensor] = None,
    sp_size: int = 1,
):
    if position_ids_rmpad is not None:
        assert position_ids_rmpad.size(-2) == 1
        assert input_ids_rmpad.size(-1) == position_ids_rmpad.size(-1)
    if sp_size <= 1:
        return input_ids_rmpad, position_ids_rmpad, 0
    _, total_seq_len = input_ids_rmpad.shape
    pad_size = (sp_size - total_seq_len % sp_size) % sp_size
    if pad_size > 0:
        input_ids_rmpad = torch.nn.functional.pad(input_ids_rmpad, (0, pad_size), value=0)
        if position_ids_rmpad is not None:
            pad_pos_ids = torch.arange(pad_size, device=position_ids_rmpad.device).unsqueeze(0)
            if position_ids_rmpad.dim() == 3:
                pad_pos_ids = pad_pos_ids.unsqueeze(0).repeat(3, 1, 1)
            position_ids_rmpad = torch.cat((position_ids_rmpad, pad_pos_ids), dim=-1)
    return input_ids_rmpad, position_ids_rmpad, pad_size


def ulysses_pad_and_slice_inputs(
    input_ids_rmpad: torch.Tensor,
    position_ids_rmpad: Optional[torch.Tensor] = None,
    sp_size: int = 1,
):
    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(input_ids_rmpad, position_ids_rmpad, sp_size)
    input_ids_rmpad = slice_input_tensor(input_ids_rmpad, dim=1, padding=False)
    if position_ids_rmpad is not None:
        position_ids_rmpad = slice_input_tensor(position_ids_rmpad, dim=1, padding=False)
    return input_ids_rmpad, position_ids_rmpad, pad_size


def validate_ulysses_config(num_heads, ulysses_sequence_size):
    if ulysses_sequence_size > 1:
        assert (
            num_heads % ulysses_sequence_size == 0
        ), f"num_heads ({num_heads}) must be divisible by ulysses sequence size({ulysses_sequence_size})"


def calculate_seq_len_per_rank(seq_len: List[int]):
    total_seq_len = max(seq_len)
    sp_size = get_ulysses_sequence_parallel_world_size()
    pad_size = (sp_size - total_seq_len % sp_size) % sp_size
    per_seq_len = (total_seq_len + pad_size) // sp_size
    start_from = per_seq_len * get_ulysses_sequence_parallel_rank()
    end_at = start_from + per_seq_len
    cur_seq_len = []
    for sl in seq_len:
        if sl <= start_from and len(cur_seq_len) == 0:
            cur_seq_len.append(0)
        elif sl <= end_at and sl > start_from:
            cur_seq_len.append(sl - start_from)
    if cur_seq_len[-1] != per_seq_len:
        cur_seq_len.append(per_seq_len)
    return cur_seq_len


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    slen, num_key_value_heads, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :].expand(slen, num_key_value_heads, n_rep, head_dim)
    return hidden_states.reshape(slen, num_key_value_heads * n_rep, head_dim)


def pad_and_mask_visual_for_ulysses(
    mask: Tensor,
    sp_size: int = 1,
    group: ProcessGroup = None,
) -> Tensor:
    if sp_size <= 1:
        return mask

    assert sp_size > 0, f"sp_size must be positive, got {sp_size}"
    assert mask is not None, "mask cannot be None for sequence parallelism"

    group = get_ulysses_sequence_parallel_group() if group is None else group
    if group is None:
        return mask

    sp_rank = get_ulysses_sequence_parallel_rank(group)

    original_seq_len = mask.size(0)

    pad_size = (sp_size - original_seq_len % sp_size) % sp_size

    if pad_size > 0:
        padding = [0] * (2 * mask.ndim)
        padding[0] = pad_size
        mask = torch.nn.functional.pad(mask.float(), padding, value=0.0)

    padded_seq_len = mask.size(0)
    chunk_size = padded_seq_len // sp_size

    rank_start = sp_rank * chunk_size
    rank_end = (sp_rank + 1) * chunk_size

    rank_mask = torch.zeros_like(mask)
    rank_mask[rank_start:rank_end] = mask[rank_start:rank_end]

    return rank_mask.bool() if mask.dtype == torch.bool else rank_mask


def get_visual_embeds_for_rank(
    visual_embeds: Tensor,
    original_mask: Tensor,
    sp_size: int,
    group: ProcessGroup = None,
) -> List[Tensor]:
    if sp_size <= 1:
        return visual_embeds

    assert sp_size > 0, f"sp_size must be positive, got {sp_size}"
    assert visual_embeds is not None, "visual_embeds cannot be None"
    assert original_mask is not None, "original_mask cannot be None"

    group = get_ulysses_sequence_parallel_group() if group is None else group
    if group is None:
        return visual_embeds

    sp_rank = get_ulysses_sequence_parallel_rank(group)
    original_seq_len = original_mask.size(0)

    pad_size = (sp_size - original_seq_len % sp_size) % sp_size
    padded_seq_len = original_seq_len + pad_size
    chunk_size = padded_seq_len // sp_size

    rank_start = sp_rank * chunk_size
    rank_end = (sp_rank + 1) * chunk_size

    rank_start_in_orig = min(rank_start, original_seq_len)
    rank_end_in_orig = min(rank_end, original_seq_len)

    if rank_start_in_orig >= original_seq_len:
        return torch.empty(
            0,
            *visual_embeds.shape[1:],
            device=visual_embeds.device,
            dtype=visual_embeds.dtype,
        )

    cumsum_mask = torch.cumsum(original_mask.int(), dim=0)

    count_before = (
        cumsum_mask[rank_start_in_orig - 1]
        if rank_start_in_orig > 0
        else torch.tensor(0, device=cumsum_mask.device, dtype=cumsum_mask.dtype)
    )

    count_up_to_end = (
        cumsum_mask[rank_end_in_orig - 1]
        if rank_end_in_orig > 0
        else torch.tensor(0, device=cumsum_mask.device, dtype=cumsum_mask.dtype)
    )

    return visual_embeds[count_before:count_up_to_end]
