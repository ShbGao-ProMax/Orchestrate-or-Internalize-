





from lmms_engine.mapping_func import register_model

from .configuration_qwen3_dllm import Qwen3DLLMConfig
from .modeling_qwen3_dllm import Qwen3DLLMForMaskedLM

register_model(
    "qwen3_dllm",
    Qwen3DLLMConfig,
    Qwen3DLLMForMaskedLM,
    model_general_type="masked_lm",
)

__all__ = ["Qwen3DLLMConfig", "Qwen3DLLMForMaskedLM"]
