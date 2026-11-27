from dataclasses import dataclass
from typing import Optional, Union

import torch
import torch.nn.functional as F
from loguru import logger
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModelOutputWithPast as HFQwen3VLModelOutputWithPast,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextAttention,
    Qwen3VLTextDecoderLayer,
    Qwen3VLTextModel,
    Qwen3VLVisionPatchEmbed,
    apply_rotary_pos_emb,
)
from transformers.utils import is_flash_attn_2_available, is_torchdynamo_compiling

from lmms_engine.parallel.sequence_parallel.ulysses import (
    gather_heads_scatter_seq,
    gather_seq_scatter_heads,
    get_ulysses_sequence_parallel_rank,
    get_ulysses_sequence_parallel_world_size,
    get_visual_embeds_for_rank,
    pad_and_mask_visual_for_ulysses,
    repeat_kv,
    slice_input_tensor,
    ulysses_pad,
)

from ..common_ops.rope import qwen3_vl_get_rope_index
from ..sequence_packing_utils import _unpad_input

if is_flash_attn_2_available():
    from flash_attn.bert_padding import index_first_axis, rearrange

from lmms_engine.kernels.attention import varlen_attn

from ..common_ops.visual import (
    parse_visual_output_with_deepstack as parse_visual_output,
)


def _distribute_deepstack_embeds_for_rank(deepstack_embeds, original_mask, sp_size):
    if sp_size <= 1:
        return deepstack_embeds

    return [
        get_visual_embeds_for_rank(
            embed,
            original_mask[..., 0].bool(),
            sp_size=sp_size,
        )
        for embed in deepstack_embeds
    ]


def _aggregate_visual_masks_and_embeds(
    image_mask,
    video_mask,
    deepstack_image_embeds,
    deepstack_video_embeds,
    original_image_mask,
    original_video_mask,
    sp_size,
):
    image_mask = image_mask[..., 0]
    video_mask = video_mask[..., 0]
    visual_pos_masks = image_mask | video_mask

    deepstack_visual_embeds = []
    if sp_size > 1:
        deepstack_image_embeds = _distribute_deepstack_embeds_for_rank(
            deepstack_image_embeds, original_image_mask, sp_size
        )
        deepstack_video_embeds = _distribute_deepstack_embeds_for_rank(
            deepstack_video_embeds, original_video_mask, sp_size
        )

    image_mask_joint = image_mask[visual_pos_masks]
    video_mask_joint = video_mask[visual_pos_masks]
    for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
        embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
        embed_joint[image_mask_joint, :] = img_embed
        embed_joint[video_mask_joint, :] = vid_embed
        deepstack_visual_embeds.append(embed_joint)

    return visual_pos_masks, deepstack_visual_embeds


def _process_single_visual_modality(mask, deepstack_embeds, original_mask, sp_size):
    mask = mask[..., 0]
    visual_pos_masks = mask

    if sp_size > 1:
        deepstack_embeds = _distribute_deepstack_embeds_for_rank(deepstack_embeds, original_mask, sp_size)

    return visual_pos_masks, deepstack_embeds


@dataclass
class Qwen3VLModelOutputWithPast(HFQwen3VLModelOutputWithPast):
    """
    Base class for the output of the Qwen3-VL model with past key values.
    It extends the HFQwen3VLModelOutputWithPast to include rope_deltas.
    """

    seq_lens: Optional[torch.IntTensor] = None
    word_idx: Optional[torch.IntTensor] = None


def patch_embed_forward(
    self: Qwen3VLVisionPatchEmbed,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    target_dtype = self.proj.weight.dtype
    proj_weight = self.proj.weight
    proj_bias = self.proj.bias
    with torch.amp.autocast(device_type="cuda", enabled=False):
        hidden_states_fp32 = hidden_states.float()
        weight_fp32 = proj_weight.view(self.embed_dim, -1).float()
        bias_fp32 = proj_bias.float() if proj_bias is not None else None
        hidden_states = F.linear(hidden_states_fp32, weight_fp32, bias_fp32)
    hidden_states = hidden_states.to(dtype=target_dtype)
    return hidden_states


def model_forward(
    self: Qwen3VLModel,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
) -> Union[tuple, Qwen3VLModelOutputWithPast]:
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if input_ids is not None:
        original_input_ids = input_ids
        input_ids, indices, cu_seq_lens, _ = _unpad_input(input_ids, attention_mask=attention_mask)
        batch_size, seq_length = original_input_ids.shape
    elif inputs_embeds is not None:
        original_inputs_embeds = inputs_embeds
        inputs_embeds, indices, cu_seq_lens, _ = _unpad_input(inputs_embeds, attention_mask=attention_mask)
        batch_size, seq_length, _ = original_inputs_embeds.shape

    if position_ids is None:
        attention_mask_tensor = (
            attention_mask if not isinstance(attention_mask, dict) else attention_mask["full_attention"]
        )
        if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
            attention_mask_tensor = torch.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
            if attention_mask_tensor.dtype.is_floating_point:
                attention_mask_tensor = attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
                attention_mask_tensor = (1.0 - attention_mask_tensor).int()

        prefill_compiled_stage = is_torchdynamo_compiling() and (
            (original_input_ids is not None and original_input_ids.shape[1] != 1)
            or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
        )
        prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
            (cache_position is not None and cache_position[0] == 0)
            or (past_key_values is None or past_key_values.get_seq_length() == 0)
        )
        if (prefill_compiled_stage or prefill_noncompiled_stage) or self.rope_deltas is None:
            position_ids, rope_deltas = qwen3_vl_get_rope_index(
                self,
                original_input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask=attention_mask_tensor,
            )
            self.rope_deltas = rope_deltas
        else:
            delta = (cache_position[0] + self.rope_deltas).to(inputs_embeds.device) if cache_position is not None else 0
            position_ids = torch.arange(seq_length, device=inputs_embeds.device)
            position_ids = position_ids.view(1, -1).expand(batch_size, -1)
            if cache_position is not None:
                delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
            position_ids = position_ids.add(delta)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

    position_ids = (
        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)
    )
    if get_ulysses_sequence_parallel_world_size() > 1:
        input_ids, position_ids, pad_size = ulysses_pad(
            input_ids.unsqueeze(0),
            position_ids,
            sp_size=get_ulysses_sequence_parallel_world_size(),
        )
        input_ids = input_ids.squeeze(0)
    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    image_mask = None
    video_mask = None

    if pixel_values is not None:
        pixel_values = pixel_values.contiguous()
        image_output = self.get_image_features(pixel_values, image_grid_thw)
        image_embeds, deepstack_image_embeds = parse_visual_output(image_output)
        image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

    if pixel_values_videos is not None:
        video_output = self.get_video_features(pixel_values_videos, video_grid_thw)
        video_embeds, deepstack_video_embeds = parse_visual_output(video_output)
        video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

    original_image_mask = image_mask.clone() if image_mask is not None else None
    original_video_mask = video_mask.clone() if video_mask is not None else None

    visual_pos_masks = None
    deepstack_visual_embeds = None
    if get_ulysses_sequence_parallel_world_size() > 1:
        sp_size = get_ulysses_sequence_parallel_world_size()
        if image_mask is not None:
            image_mask = pad_and_mask_visual_for_ulysses(image_mask, sp_size=sp_size)
        if video_mask is not None:
            video_mask = pad_and_mask_visual_for_ulysses(video_mask, sp_size=sp_size)

    if image_mask is not None and video_mask is not None:
        visual_pos_masks, deepstack_visual_embeds = _aggregate_visual_masks_and_embeds(
            image_mask,
            video_mask,
            deepstack_image_embeds,
            deepstack_video_embeds,
            original_image_mask,
            original_video_mask,
            sp_size=get_ulysses_sequence_parallel_world_size(),
        )
    elif image_mask is not None:
        visual_pos_masks, deepstack_visual_embeds = _process_single_visual_modality(
            image_mask,
            deepstack_image_embeds,
            original_image_mask,
            sp_size=get_ulysses_sequence_parallel_world_size(),
        )
    elif video_mask is not None:
        visual_pos_masks, deepstack_visual_embeds = _process_single_visual_modality(
            video_mask,
            deepstack_video_embeds,
            original_video_mask,
            sp_size=get_ulysses_sequence_parallel_world_size(),
        )

    if get_ulysses_sequence_parallel_world_size() > 1 and visual_pos_masks is not None:
        visual_pos_masks = slice_input_tensor(visual_pos_masks, dim=0)

    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
        indices=indices,
        cu_seq_lens=cu_seq_lens,
        **kwargs,
    )

    return Qwen3VLModelOutputWithPast(
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        rope_deltas=self.rope_deltas,
        seq_lens=cu_seq_lens,
        word_idx=indices,
    )


def text_model_forward(
    self: Qwen3VLTextModel,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    visual_pos_masks: Optional[torch.Tensor] = None,
    deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
    indices: Optional[torch.LongTensor] = None,
    cu_seq_lens: Optional[torch.LongTensor] = None,
    **kwargs,
) -> Union[tuple, BaseModelOutputWithPast]:
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if use_cache and past_key_values is None and not torch.jit.is_tracing():
        past_key_values = DynamicCache(config=self.config)

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens,
            past_seen_tokens + inputs_embeds.shape[1],
            device=inputs_embeds.device,
        )

    if position_ids is None:
        position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
    elif position_ids.ndim == 2:
        position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        text_position_ids = position_ids[0]
        position_ids = position_ids[1:]
    else:
        text_position_ids = position_ids[0]


    hidden_states = inputs_embeds

    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    for layer_idx, decoder_layer in enumerate(self.layers):
        layer_outputs = decoder_layer(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=text_position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            cu_seq_lens=cu_seq_lens,
            indices=indices,
            **kwargs,
        )
        hidden_states = layer_outputs

        if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
            hidden_states = self._deepstack_process(
                hidden_states,
                visual_pos_masks,
                deepstack_visual_embeds[layer_idx],
            )

    hidden_states = self.norm(hidden_states)

    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=past_key_values,
    )


def decoder_layer_forward(
    self: Qwen3VLTextDecoderLayer,
    hidden_states: torch.Tensor,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    use_cache: Optional[bool] = False,
    cache_position: Optional[torch.LongTensor] = None,
    indices: Optional[torch.LongTensor] = None,
    cu_seq_lens: Optional[torch.LongTensor] = None,
    **kwargs,
) -> torch.Tensor:
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        indices=indices,
        cu_seq_lens=cu_seq_lens,
        **kwargs,
    )
    hidden_states = residual + hidden_states

    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


def attn_forward(
    self: Qwen3VLTextAttention,
    hidden_states: torch.Tensor,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    position_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values: Optional[Cache] = None,
    cache_position: Optional[torch.LongTensor] = None,
    indices: Optional[torch.LongTensor] = None,
    cu_seq_lens: Optional[torch.LongTensor] = None,
    **kwargs,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    ulysses_sp_size = get_ulysses_sequence_parallel_world_size()
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape))
    value_states = self.v_proj(hidden_states).view(hidden_shape)

    cos, sin = position_embeddings
    if ulysses_sp_size > 1:
        assert position_ids is not None, (
            f"position_ids is required for Ulysses sequence parallelism " f"(sp_size={ulysses_sp_size}). Got None."
        )

        repeats = max(ulysses_sp_size // key_states.size(1), 1)
        key_states = repeat_kv(key_states, repeats)
        value_states = repeat_kv(value_states, repeats)

        query_states = gather_seq_scatter_heads(query_states, seq_dim=0, head_dim=1)
        key_states = gather_seq_scatter_heads(key_states, seq_dim=0, head_dim=1)
        value_states = gather_seq_scatter_heads(value_states, seq_dim=0, head_dim=1)
        if cu_seq_lens is not None:
            seq_len_tensor = torch.tensor(
                query_states.shape[0],
                device=cu_seq_lens.device,
                dtype=cu_seq_lens.dtype,
            )
            needs_append = (cu_seq_lens.max() < seq_len_tensor).item()
            if needs_append:
                cu_seq_lens = torch.cat([cu_seq_lens, seq_len_tensor.unsqueeze(0)])
    query_states = query_states.unsqueeze(0).transpose(1, 2)
    key_states = key_states.unsqueeze(0).transpose(1, 2)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

    if cu_seq_lens is not None:
        max_seqlen = torch.diff(cu_seq_lens).max().item()
    else:
        max_seqlen = None

    query_states = query_states.transpose(1, 2).squeeze(0)
    key_states = key_states.transpose(1, 2).squeeze(0)

    window_size = (-1, -1)

    attn_output = varlen_attn(
        q=query_states,
        k=key_states,
        v=value_states,
        cu_seqlens_q=cu_seq_lens,
        cu_seqlens_k=cu_seq_lens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        causal=True,
        window_size=window_size,
        softmax_scale=self.head_dim**-0.5,
        dropout_p=0.0,
        backend=self.config._attn_implementation,
    )

    if ulysses_sp_size > 1:
        attn_output = gather_heads_scatter_seq(attn_output, seq_dim=0, head_dim=1)

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, None
