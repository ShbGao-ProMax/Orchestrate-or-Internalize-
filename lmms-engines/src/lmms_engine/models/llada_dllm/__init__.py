





from lmms_engine.mapping_func import register_model

from .configuration_llada_dllm import LLaDADLLMConfig
from .modeling_llada_dllm import LLaDADLLMForMaskedLM

register_model(
    "llada_dllm",
    LLaDADLLMConfig,
    LLaDADLLMForMaskedLM,
    model_general_type="masked_lm",
)

__all__ = ["LLaDADLLMConfig", "LLaDADLLMForMaskedLM"]
