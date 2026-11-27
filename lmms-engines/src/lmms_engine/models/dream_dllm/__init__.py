





from lmms_engine.mapping_func import register_model

from .configuration_dream_dllm import DreamDLLMConfig
from .modeling_dream_dllm import DreamDLLMForMaskedLM

register_model(
    "dream_dllm",
    DreamDLLMConfig,
    DreamDLLMForMaskedLM,
    model_general_type="masked_lm",
)

__all__ = ["DreamDLLMConfig", "DreamDLLMForMaskedLM"]
