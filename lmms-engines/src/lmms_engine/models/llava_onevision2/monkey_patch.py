
from functools import partial
from types import MethodType

from loguru import logger
from transformers import PreTrainedModel

try:
    from liger_kernel.transformers.monkey_patch import (
        _patch_layer_norm_module,
        _patch_rms_norm_module,
        _patch_swiglu_module,
    )
    from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
except ImportError:
    _patch_layer_norm_module = None
    _patch_rms_norm_module = None
    _patch_swiglu_module = None
    LigerSwiGLUMLP = None
    logger.warning("liger kernel not installed; OV2 liger patch will be a no-op.")

from lmms_engine.models.monkey_patch import MONKEY_PATCHER

from .llava_onevision2_ops import _register_ov2_module, causal_lm_forward, model_forward



def _bind_causal_lm_forward(model, *, loss_fn: str, use_rmpad: bool) -> None:
    bound = partial(causal_lm_forward, loss_fn=loss_fn, use_rmpad=use_rmpad)

    def _forward(self, *args, **kwargs):
        return bound(self, *args, **kwargs)

    model.forward = MethodType(_forward, model)


def _bind_outer_model_forward(model) -> None:
    ov2_model = getattr(model, "model", None)
    if ov2_model is None:
        logger.warning("OV2: model.model not found; cannot bind outer model_forward.")
        return
    _register_ov2_module(model)
    ov2_model.forward = MethodType(model_forward, ov2_model)


def _patch_qwen3_text_submodules(language_model, *, rms_norm: bool, swiglu: bool) -> None:
    if language_model is None:
        return
    if _patch_rms_norm_module is None:
        return

    if rms_norm and hasattr(language_model, "norm"):
        _patch_rms_norm_module(language_model.norm)

    for decoder_layer in getattr(language_model, "layers", []):
        if rms_norm:
            if hasattr(decoder_layer, "input_layernorm"):
                _patch_rms_norm_module(decoder_layer.input_layernorm)
            if hasattr(decoder_layer, "post_attention_layernorm"):
                _patch_rms_norm_module(decoder_layer.post_attention_layernorm)
            self_attn = getattr(decoder_layer, "self_attn", None)
            if self_attn is not None:
                if getattr(self_attn, "q_norm", None) is not None:
                    _patch_rms_norm_module(self_attn.q_norm)
                if getattr(self_attn, "k_norm", None) is not None:
                    _patch_rms_norm_module(self_attn.k_norm)
        if swiglu and _patch_swiglu_module is not None and LigerSwiGLUMLP is not None:
            if hasattr(decoder_layer, "mlp"):
                _patch_swiglu_module(decoder_layer.mlp, LigerSwiGLUMLP)


def _patch_ov2_vision_layer_norms(visual) -> None:
    if visual is None or _patch_layer_norm_module is None:
        return
    if hasattr(visual, "layernorm_pre"):
        _patch_layer_norm_module(visual.layernorm_pre)
    if getattr(visual, "layernorm_post", None) is not None:
        _patch_layer_norm_module(visual.layernorm_post)
    encoder = getattr(visual, "encoder", None)
    if encoder is None:
        return
    for vlayer in getattr(encoder, "layers", []):
        if hasattr(vlayer, "layer_norm1"):
            _patch_layer_norm_module(vlayer.layer_norm1)
        if hasattr(vlayer, "layer_norm2"):
            _patch_layer_norm_module(vlayer.layer_norm2)




@MONKEY_PATCHER.register("llava_onevision2", "liger")
def apply_liger_kernel_to_llava_onevision2(
    rope: bool = True,
    cross_entropy: bool = False,
    fused_linear_cross_entropy: bool = True,
    rms_norm: bool = True,
    swiglu: bool = True,
    layer_norm: bool = True,
    model: PreTrainedModel = None,
) -> None:
    if model is None:
        logger.warning("OV2 liger patch skipped: no model instance passed.")
        return

    from lmms_engine.models.qwen3.monkey_patch import apply_liger_kernel_to_qwen3

    apply_liger_kernel_to_qwen3(
        rope=rope,
        cross_entropy=cross_entropy,
        fused_linear_cross_entropy=False,
        rms_norm=rms_norm,
        swiglu=swiglu,
        model=None,
        use_rmpad=False,
    )

    ov2_model = getattr(model, "model", None)
    if ov2_model is None:
        logger.warning("OV2 liger patch: model.model not found; aborting.")
        return
    _patch_qwen3_text_submodules(
        getattr(ov2_model, "language_model", None),
        rms_norm=rms_norm,
        swiglu=swiglu,
    )
    if layer_norm:
        _patch_ov2_vision_layer_norms(getattr(ov2_model, "visual", None))

    if fused_linear_cross_entropy:
        _register_ov2_module(model)
        _bind_causal_lm_forward(model, loss_fn="lce", use_rmpad=False)


@MONKEY_PATCHER.register("llava_onevision2", "rmpad")
def apply_rmpad_to_llava_onevision2(
    model: PreTrainedModel = None,
) -> None:
    if model is None:
        logger.warning("OV2 rmpad patch skipped: no model instance passed.")
        return

    from lmms_engine.models.qwen3.monkey_patch import apply_liger_kernel_to_qwen3

    apply_liger_kernel_to_qwen3(
        rope=False,
        cross_entropy=False,
        fused_linear_cross_entropy=False,
        rms_norm=False,
        swiglu=False,
        model=None,
        use_rmpad=True,
    )

    _bind_outer_model_forward(model)

    current_loss_fn = _detect_bound_loss_fn(model)
    _bind_causal_lm_forward(
        model,
        loss_fn=current_loss_fn or "ce",
        use_rmpad=True,
    )


def _detect_bound_loss_fn(model) -> str:
    fwd = getattr(model, "forward", None)
    if fwd is None:
        return None
    inner = getattr(fwd, "__func__", None)
    if inner is None:
        return None
    closure = getattr(inner, "__closure__", None) or ()
    for cell in closure:
        try:
            val = cell.cell_contents
        except ValueError:
            continue
        if isinstance(val, partial):
            return val.keywords.get("loss_fn")
    return None
