
from typing import List, Optional, Tuple, Union

import torch
from transformers.cache_utils import Cache

from ..common_ops.loss import compute_lm_loss
from ..sequence_packing_utils import _unpad_input

_OV2_MODULES = {}


def _register_ov2_module(model):
    import sys

    inner = getattr(model, "model", model)
    cls = type(inner)
    mod = sys.modules.get(cls.__module__)
    if mod is None:
        return
    _OV2_MODULES["modeling"] = mod
    _OV2_MODULES["ModelOutputWithPast"] = getattr(mod, "LlavaOnevision2ModelOutputWithPast", None)
    _OV2_MODULES["CausalLMOutputWithPast"] = getattr(mod, "LlavaOnevision2CausalLMOutputWithPast", None)


def model_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    patch_positions: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    second_per_grid_ts: Optional[torch.Tensor] = None,
    **kwargs,
):
    return_dict = True if return_dict is None else return_dict

    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    if pixel_values is not None:
        image_embeds = self.get_image_features(pixel_values, image_grid_thw, patch_positions=patch_positions)
        image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

    if pixel_values_videos is not None:
        video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw, patch_positions=patch_positions)
        video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)


    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=True,
        cache_position=cache_position,
        **kwargs,
    )

    ModelOutputCls = _OV2_MODULES.get("ModelOutputWithPast")

    out = ModelOutputCls(
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
    )
    out["seq_lens"] = getattr(outputs, "seq_lens", None)
    out["word_idx"] = getattr(outputs, "word_idx", None)
    return out if return_dict else out.to_tuple()


def _compute_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    seq_lens: Optional[torch.Tensor],
    word_idx: Optional[torch.Tensor],
    lm_head_weight: torch.Tensor,
    loss_fn: str,
    use_rmpad: bool,
    text_config,
    kwargs: dict,
) -> torch.Tensor:
    return compute_lm_loss(
        hidden_states=hidden_states,
        labels=labels,
        lm_head_weight=lm_head_weight,
        hidden_size=text_config.hidden_size,
        loss_fn=loss_fn,
        use_rmpad=use_rmpad,
        seq_lens=seq_lens,
        word_idx=word_idx,
        kwargs=kwargs,
    )


def causal_lm_forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    patch_positions: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    second_per_grid_ts: Optional[torch.Tensor] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    loss_fn: str = "lce",
    use_rmpad: bool = False,
    **kwargs,
):
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        patch_positions=patch_positions,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=second_per_grid_ts,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        cache_position=cache_position,
        **kwargs,
    )

    hidden_states = outputs[0]

    seq_lens = outputs.get("seq_lens", None) if hasattr(outputs, "get") else None
    word_idx = outputs.get("word_idx", None) if hasattr(outputs, "get") else None

    loss = None
    logits = None
    text_config = getattr(self.config, "text_config", self.config)

    if labels is not None:
        loss = _compute_loss(
            hidden_states=hidden_states,
            labels=labels,
            seq_lens=seq_lens,
            word_idx=word_idx,
            lm_head_weight=self.lm_head.weight,
            loss_fn=loss_fn,
            use_rmpad=use_rmpad,
            text_config=text_config,
            kwargs=kwargs,
        )
    else:
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

    OutputCls = _OV2_MODULES.get("CausalLMOutputWithPast")
    return OutputCls(
        loss=loss,
        logits=logits,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
    )
