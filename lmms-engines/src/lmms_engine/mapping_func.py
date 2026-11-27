from typing import Literal

from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMaskedLM,
    PretrainedConfig,
)
from transformers.modeling_utils import PreTrainedModel

DATASET_MAPPING = {}
DATAPROCESSOR_MAPPING = {}

from loguru import logger

try:
    import fla
except ImportError as e:
    logger.warning(f"Failed to import the lib 'fla'. If you do not need it, you can ignore this warning.")


def register_processor(processor_type: str):
    def decorator(cls):
        if processor_type in DATAPROCESSOR_MAPPING:
            raise ValueError(f"Processor type {processor_type} is already registered.")
        DATAPROCESSOR_MAPPING[processor_type] = cls
        return cls

    return decorator


def register_dataset(dataset_type: str):
    def decorator(cls):
        if dataset_type in DATASET_MAPPING:
            raise ValueError(f"Dataset type {dataset_type} is already registered.")
        DATASET_MAPPING[dataset_type] = cls
        return cls

    return decorator


AUTO_REGISTER_MODEL_MAPPING = {
    "causal_lm": AutoModelForCausalLM,
    "masked_lm": AutoModelForMaskedLM,
    "image_text_to_text": AutoModelForImageTextToText,
    "general": AutoModel,
}


def register_model(
    model_type: str,
    model_config: PretrainedConfig,
    model_class: PreTrainedModel,
    model_general_type: Literal["causal_lm", "masked_lm", "image_text_to_text", "general"] = "causal_lm",
):
    AutoConfig.register(model_type, model_config, exist_ok=True)
    AUTO_REGISTER_MODEL_MAPPING[model_general_type].register(model_config, model_class)


def create_model_from_pretrained(
    load_from_pretrained_path,
    model_general_type: str | None = None,
    trust_remote_code: bool = False,
):
    config = AutoConfig.from_pretrained(load_from_pretrained_path, trust_remote_code=trust_remote_code)

    if model_general_type is not None:
        if model_general_type not in AUTO_REGISTER_MODEL_MAPPING:
            raise ValueError(
                f"Unknown model_general_type={model_general_type!r}; "
                f"choose one of {list(AUTO_REGISTER_MODEL_MAPPING)}"
            )
        return AUTO_REGISTER_MODEL_MAPPING[model_general_type]

    if type(config) in AutoModelForCausalLM._model_mapping.keys():
        model_class = AutoModelForCausalLM
    elif type(config) in AutoModelForImageTextToText._model_mapping.keys():
        model_class = AutoModelForImageTextToText
    elif type(config) in AutoModelForMaskedLM._model_mapping.keys():
        model_class = AutoModelForMaskedLM
    elif type(config) in AutoModel._model_mapping.keys():
        model_class = AutoModel
    else:
        auto_map = getattr(config, "auto_map", None) or {}
        if "AutoModelForImageTextToText" in auto_map:
            model_class = AutoModelForImageTextToText
        elif "AutoModelForCausalLM" in auto_map:
            model_class = AutoModelForCausalLM
        elif "AutoModelForMaskedLM" in auto_map:
            model_class = AutoModelForMaskedLM
        elif "AutoModel" in auto_map:
            model_class = AutoModel
        else:
            raise ValueError(f"Model {load_from_pretrained_path} is not supported.")
    return model_class


def create_model_from_config(model_type, config, model_general_type: str | None = None):
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if model_type not in CONFIG_MAPPING:
        raise ValueError(f"Model type '{model_type}' is not found in CONFIG_MAPPING.")
    config_class = CONFIG_MAPPING[model_type]
    m_config = config_class(**config)

    if model_general_type is not None:
        if model_general_type not in AUTO_REGISTER_MODEL_MAPPING:
            raise ValueError(
                f"Unknown model_general_type={model_general_type!r}; "
                f"choose one of {list(AUTO_REGISTER_MODEL_MAPPING)}"
            )
        return AUTO_REGISTER_MODEL_MAPPING[model_general_type], m_config

    if type(m_config) in AutoModelForCausalLM._model_mapping.keys():
        model_class = AutoModelForCausalLM
    elif type(m_config) in AutoModelForImageTextToText._model_mapping.keys():
        model_class = AutoModelForImageTextToText
    elif type(m_config) in AutoModelForMaskedLM._model_mapping.keys():
        model_class = AutoModelForMaskedLM
    elif type(m_config) in AutoModel._model_mapping.keys():
        model_class = AutoModel
    else:
        raise ValueError(f"Model type '{model_type}' is not in any AutoModel mapping.")
    return model_class, m_config
