
import logging
import os
from typing import Any, Optional
from uuid import uuid4

import torch
from decord import VideoReader, cpu
from qwen_vl_utils import fetch_video
from torchvision.transforms.functional import to_pil_image

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class CropVideoTool(BaseTool):

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instance_dict: dict[str, dict] = {}
        self.video_root: str = config.get("video_root") or os.environ.get("VIDEO_ROOT", "")
        self.fps: float = float(config.get("fps", 1.0))
        self.min_frames: int = int(config.get("min_frames", 1))
        self.max_frames: int = int(config.get("max_frames", 128))
        self.min_pixels: int = int(config.get("min_pixels", 28 * 28))
        self.max_pixels: int = int(config.get("max_pixels", 224 * 224))

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())
        create_kwargs = kwargs.get("create_kwargs") or {}
        self._instance_dict[instance_id] = {
            "tool_call_count": 0,
            "errors": 0,
            "video_path": create_kwargs.get("video_path"),
        }
        return instance_id, ToolResponse()

    def _resolve_path(self, p: str) -> str:
        if p.startswith("file://"):
            p = p[len("file://"):]
        if self.video_root and not os.path.isabs(p):
            p = os.path.join(self.video_root, p)
        return p

    def _video_duration(self, video_path: str) -> tuple[float, float]:
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        fps = float(vr.get_avg_fps())
        if fps <= 0:
            raise ValueError(f"invalid video fps: {fps}")
        return len(vr) / fps, fps

    def _clamp_window(self, video_path: str, start_time: float, end_time: float) -> tuple[float, float]:
        duration, native_fps = self._video_duration(video_path)
        frame_margin = max(1.0 / native_fps, 1e-3)
        if duration <= frame_margin:
            raise ValueError(f"video duration too short: {duration}")

        orig = (float(start_time), float(end_time))
        max_end = max(frame_margin, duration - frame_margin)
        min_window = min(max(1.0 / self.fps, frame_margin), max_end)

        start_time = max(0.0, orig[0])
        end_time = max(orig[1], start_time + min_window)
        end_time = min(end_time, max_end)
        if start_time >= end_time:
            start_time = max(0.0, end_time - min_window)
        if end_time <= start_time:
            end_time = min(max_end, start_time + frame_margin)

        if (start_time, end_time) != orig:
            logger.warning(
                "[CropVideoTool] clamped crop window for %s: [%.3f, %.3f] -> [%.3f, %.3f] (duration=%.3f)",
                video_path,
                orig[0],
                orig[1],
                start_time,
                end_time,
                duration,
            )
        return start_time, end_time

    def _crop(self, video_path: str, start_time: float, end_time: float):
        video_path = self._resolve_path(video_path)
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        start_time, end_time = self._clamp_window(video_path, float(start_time), float(end_time))
        if end_time <= start_time:
            raise ValueError(f"end_time ({end_time}) must be greater than start_time ({start_time})")

        video_ele = {
            "type": "video",
            "video": f"file://{video_path}",
            "fps": self.fps,
            "min_frames": self.min_frames,
            "max_frames": self.max_frames,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
            "video_start": float(start_time),
            "video_end": float(end_time),
        }
        frames = fetch_video(video_ele)
        if isinstance(frames, tuple):
            frames = frames[0]
        frames = frames.to(torch.uint8)
        images = [to_pil_image(f).convert("RGB") for f in frames]
        return images

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        st = self._instance_dict.setdefault(instance_id, {"tool_call_count": 0, "errors": 0})
        st["tool_call_count"] += 1

        try:
            injected_path = st.get("video_path")
            video_path = injected_path or parameters.get("video_path")
            start_time = parameters.get("start_time")
            end_time = parameters.get("end_time")
            if video_path is None or start_time is None or end_time is None:
                raise ValueError("video_path / start_time / end_time are required")
            images = self._crop(str(video_path), float(start_time), float(end_time))
        except Exception as e:
            st["errors"] += 1
            err = f"Tool execution failed: {e}"
            logger.error(f"[CropVideoTool] {err}")
            return ToolResponse(text=err), 0.0, {"error": str(e)}

        success_msg = "The tool executed successfully. Here are the processed result :\n"
        return ToolResponse(text=success_msg, image=images), 0.0, {"num_frames": len(images)}

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        return float(self._instance_dict.get(instance_id, {}).get("tool_call_count", 0))

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)
