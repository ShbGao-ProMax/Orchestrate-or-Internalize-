from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lmms_engine.train.config import TrainingArguments

MODEL_TO_PARALLEL_METHOD = {}

try:
    from .qwen3_5_moe.parallelize import apply_qwen3_5_moe_parallelize_fn

    MODEL_TO_PARALLEL_METHOD["qwen3_5_moe"] = apply_qwen3_5_moe_parallelize_fn
except (ImportError, ModuleNotFoundError):
    pass

try:
    from .qwen3_moe.parallelize import apply_qwen3_moe_parallelize_fn

    MODEL_TO_PARALLEL_METHOD["qwen3_moe"] = apply_qwen3_moe_parallelize_fn
except (ImportError, ModuleNotFoundError):
    pass

try:
    from .qwen3_omni_moe.parallelize import apply_qwen3_omni_moe_parallelize_fn

    MODEL_TO_PARALLEL_METHOD["qwen3_omni_moe"] = apply_qwen3_omni_moe_parallelize_fn
    MODEL_TO_PARALLEL_METHOD["qwen3_omni_moe_thinker"] = apply_qwen3_omni_moe_parallelize_fn
except (ImportError, ModuleNotFoundError):
    pass

try:
    from .qwen3_vl.parallelize import apply_qwen3_vl_parallelize_fn

    MODEL_TO_PARALLEL_METHOD["qwen3_vl"] = apply_qwen3_vl_parallelize_fn
except (ImportError, ModuleNotFoundError):
    pass

try:
    from .qwen3_vl_moe.parallelize import apply_qwen3_vl_moe_parallelize_fn

    MODEL_TO_PARALLEL_METHOD["qwen3_vl_moe"] = apply_qwen3_vl_moe_parallelize_fn
except (ImportError, ModuleNotFoundError):
    pass


def apply_parallelize(model, model_type, train_args: "TrainingArguments", **kwargs):
    if model_type not in MODEL_TO_PARALLEL_METHOD:
        raise ValueError(f"Model type {model_type} not supported")

    return MODEL_TO_PARALLEL_METHOD[model_type](model, train_args, **kwargs)
