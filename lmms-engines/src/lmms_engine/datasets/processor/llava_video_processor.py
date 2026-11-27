from typing import List, Optional, Tuple

import torch
from PIL import Image
from transformers import LlavaOnevisionProcessor
from transformers.models.llava_onevision.processing_llava_onevision import (
    LlavaOnevisionProcessorKwargs,
)

from lmms_engine.mapping_func import register_processor
from lmms_engine.utils import DataUtilities

from .config import ProcessorConfig
from .llava_processor import LLaVADataProcessor


@register_processor("llava_video")
class LLaVAVideoDataProcessor(LLaVADataProcessor):
    def __init__(self, config: ProcessorConfig) -> None:
        super().__init__(config)
        self.video_token = "<video>"
        self.image_token = "<image>"

    def process(
        self,
        images: Optional[List[Image.Image]] = None,
        hf_messages: List[dict] = None,
        videos: Optional[List[torch.Tensor]] = None,
        video_metadata: Optional[dict] = None,
        **kwargs,
    ):
        slow_fast_params = {}
        for key in ["faster_token_stride", "mm_spatial_pool_stride", "mm_spatial_pool_mode"]:
            if key in kwargs:
                slow_fast_params[key] = kwargs.pop(key)

        output_kwargs = self.processor._merge_kwargs(
            LlavaOnevisionProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        num_image_tokens = []
        num_video_tokens = []
        image_inputs = {}
        video_inputs = {}

        if images is not None and len(images) > 0:
            image_inputs = self.processor.image_processor(images, return_tensors="pt", **output_kwargs["images_kwargs"])
            height = image_inputs["pixel_values"].shape[-2]
            width = image_inputs["pixel_values"].shape[-1]

            for image_size in image_inputs["image_sizes"]:
                num_tokens = self.processor._get_number_of_features(
                    image_size[0].item(), image_size[1].item(), height, width
                )
                num_image_tokens.append(num_tokens)

        if videos is not None and len(videos) > 0:
            video_inputs = self.processor.video_processor(
                videos, return_tensors="pt", **output_kwargs.get("videos_kwargs", {})
            )

            pixel_values_videos = video_inputs.get("pixel_values_videos", [])

            for one_video in pixel_values_videos:
                if isinstance(one_video, (list, tuple)):
                    import numpy as np

                    one_video = np.array(one_video)

                num_frames = one_video.shape[0]

                patches_height_width = int(self.processor.num_image_tokens**0.5)
                num_tokens = self._calculate_video_tokens(num_frames, patches_height_width, **slow_fast_params)

                num_video_tokens.append(num_tokens)

        inputs = self.get_video_template_labels(hf_messages, num_image_tokens, num_video_tokens)

        if images is not None and len(image_inputs) > 0:
            inputs["pixel_values"] = image_inputs["pixel_values"]
            inputs["image_sizes"] = image_inputs["image_sizes"]

        if videos is not None and len(video_inputs) > 0:
            inputs["pixel_values_videos"] = video_inputs.get("pixel_values_videos")

        return inputs

    def get_video_template_labels(
        self,
        hf_messages: List[dict],
        num_image_tokens: List[int],
        num_video_tokens: List[int],
    ):
        image_token_index = self.processor.tokenizer.convert_tokens_to_ids(self.processor.image_token)
        video_token_index = self.processor.tokenizer.convert_tokens_to_ids(self.processor.video_token)
        unmask_tokens_idx = [self.processor.tokenizer.convert_tokens_to_ids(t) for t in self.special_tokens]

        input_id, target = [], []
        image_idx = 0
        video_idx = 0

        for message in hf_messages:
            role = message["role"]
            encode_id = DataUtilities.apply_chat_template(self.processor, [message])

            if image_token_index in encode_id and num_image_tokens and image_idx < len(num_image_tokens):
                encode_id, used_images = self._expand_visual_tokens(
                    encode_id, num_image_tokens, image_idx, image_token_index
                )
                image_idx += used_images

            if video_token_index in encode_id and num_video_tokens and video_idx < len(num_video_tokens):
                encode_id, used_videos = self._expand_visual_tokens(
                    encode_id, num_video_tokens, video_idx, video_token_index
                )
                video_idx += used_videos

            input_id += encode_id

            if role in ["user", "system"]:
                target += [-100] * len(encode_id)
            else:
                encode_id_copy = list(encode_id)
                encode_id_copy[:3] = [-100] * 3
                target += encode_id_copy

        assert len(input_id) == len(target), f"{len(input_id)} != {len(target)}"

        for idx, token_id in enumerate(input_id):
            if token_id in unmask_tokens_idx:
                target[idx] = token_id
            if token_id == image_token_index:
                target[idx] = image_token_index
            if token_id == video_token_index:
                target[idx] = video_token_index

        input_id = torch.tensor(input_id, dtype=torch.long)
        target = torch.tensor(target, dtype=torch.long)

        return dict(
            input_ids=input_id,
            labels=target,
        )

    def _expand_visual_tokens(
        self,
        encode_id: List[int],
        num_tokens: List[int],
        start_from: int = 0,
        token_id: int = None,
    ) -> Tuple[List[int], int]:
        if token_id is None:
            token_id = self.image_token_id

        visual_pos = [i for i, x in enumerate(encode_id) if x == token_id]

        expanded_encode_id = []
        prev = 0

        for idx, pos in enumerate(visual_pos):
            expanded_encode_id.extend(encode_id[prev:pos])

            if (idx + start_from) < len(num_tokens):
                expanded_encode_id.extend([token_id] * num_tokens[idx + start_from])
            else:
                expanded_encode_id.append(token_id)

            prev = pos + 1

            if idx == len(visual_pos) - 1:
                expanded_encode_id.extend(encode_id[prev:])

        return expanded_encode_id, len(visual_pos)

    def _calculate_video_tokens(
        self,
        num_frames: int,
        patches_height_width: int,
        **kwargs,
    ) -> int:

        extra_kwargs = getattr(self.config, "extra_kwargs", {}) or {}

        faster_token_stride = kwargs.get("faster_token_stride", extra_kwargs.get("faster_token_stride", None))
        mm_spatial_pool_stride = kwargs.get("mm_spatial_pool_stride", extra_kwargs.get("mm_spatial_pool_stride", 2))

        if faster_token_stride is not None and mm_spatial_pool_stride > 1:

            pooled_slow = (patches_height_width + 1) // mm_spatial_pool_stride
            pooled_fast = (patches_height_width + 1) // (mm_spatial_pool_stride * 2)

            num_slow_frames = (num_frames + faster_token_stride - 1) // faster_token_stride
            num_fast_frames = num_frames - num_slow_frames

            slow_tokens = num_slow_frames * (pooled_slow * pooled_slow + 1)
            fast_tokens = num_fast_frames * (pooled_fast * pooled_fast + 1)

            num_tokens = slow_tokens + fast_tokens + 1
        else:
            pooled_height_width = (patches_height_width + 1) // mm_spatial_pool_stride
            num_tokens = (num_frames * pooled_height_width * pooled_height_width) + 1

        return num_tokens

    @staticmethod
    def inject_time_instruction(
        messages: List[dict],
        video_time: float,
        num_frames: int,
        frame_time: str,
    ) -> List[dict]:
        if not messages:
            return messages

        time_instruction = (
            f"The video lasts for {video_time:.2f} seconds, and {num_frames} frames "
            f"are uniformly sampled from it. These frames are located at {frame_time}. "
            f"Please answer the following questions related to this video."
        )

        for i, message in enumerate(messages):
            if message.get("role") == "user":
                content = message.get("content", "")

                if isinstance(content, list):
                    new_content = []
                    text_inserted = False

                    for item in content:
                        new_content.append(item)
                        if item.get("type") in ["video_url", "image_url"] and not text_inserted:
                            new_content.append({"type": "text", "text": time_instruction})
                            text_inserted = True

                    if not text_inserted:
                        new_content.insert(0, {"type": "text", "text": time_instruction})

                    messages[i]["content"] = new_content
                else:
                    messages[i]["content"] = f"{time_instruction}\n{content}"

                break

        return messages
