from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from lmms_engine.mapping_func import register_processor
from lmms_engine.models.wanvideo import WanVideoProcessor as WanVideoModelProcessor


@register_processor("wanvideo")
class WanVideoDataProcessor:
    def __init__(self, config, model_id=None):
        self.config = config
        self.model_id = model_id

    def apply_prompt_template(self, hf_messages: str) -> str:
        prompt = hf_messages[0]["content"][1]["text"]
        return prompt

    def save_pretrained(self, save_directory: str):
        pass

    def build(self):
        wanvideo_kwargs = self.config.extra_kwargs
        self.processor = WanVideoModelProcessor(**wanvideo_kwargs)
        self.tokenizer = self.processor.tokenizer

    def process(self, images: List[Image.Image], hf_messages, videos=None, **kwargs) -> Dict[str, Any]:
        if hf_messages is None:
            hf_messages = ""

        formatted_prompt = self.apply_prompt_template(hf_messages)

        if self.tokenizer is not None:
            text_inputs = self.tokenizer(
                formatted_prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
        else:
            text_inputs = {
                "input_ids": torch.zeros((1, 256), dtype=torch.long),
                "attention_mask": torch.ones((1, 256), dtype=torch.long),
            }

        if videos is not None and len(videos) > 0:
            video_frames = videos[0] if isinstance(videos[0], list) else videos
            video_inputs = self.processor.image_processor.preprocess(
                video_frames,
                return_tensors="pt",
            )
            pixel_values = video_inputs["pixel_values"]
        else:
            raise ValueError("No video frames provided")

        output = {
            "video": pixel_values.squeeze(0),
            "input_ids": text_inputs["input_ids"].squeeze(0),
            "attention_mask": text_inputs["attention_mask"].squeeze(0),
        }
        return output
