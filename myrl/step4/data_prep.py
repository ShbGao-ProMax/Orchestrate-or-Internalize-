import argparse
import io
import os

os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")

import pandas as pd
import torch
from qwen_vl_utils import fetch_video
from torchvision.transforms.functional import to_pil_image



def _decode_to_png_bytes(abs_path: str, max_frames: int, max_pixels: int) -> list[dict]:
    ele = {
        "type": "video",
        "video": f"file://{abs_path}",
        "fps": 1,
        "min_frames": 1,
        "max_frames": max_frames,
        "min_pixels": 28 * 28,
        "max_pixels": max_pixels,
    }
    frames = fetch_video(ele)
    if isinstance(frames, tuple):
        frames = frames[0]
    frames = frames.to(torch.uint8)
    out = []
    for f in frames:
        img = to_pil_image(f).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out.append({"bytes": buf.getvalue()})
    return out


def _rewrite_video_to_images(prompt: list, n_frames: int) -> list:
    new = []
    for m in prompt:
        c = m["content"]
        if isinstance(c, str):
            c = c.replace("<video>", "<image>" * n_frames)
        new.append({"role": m["role"], "content": c})
    return new


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=os.path.join(os.path.dirname(__file__), "data"))
    parser.add_argument("--n_train", type=int, default=60)
    parser.add_argument("--n_test", type=int, default=12)
    parser.add_argument("--max_frames", type=int, default=128, help="initial-load video frame cap")
    parser.add_argument("--max_pixels", type=int, default=50176, help="per-frame pixel cap (224*224)")
    parser.add_argument("--tag", default="224", help="suffix for output parquet filenames, e.g. train_<tag>.parquet")
    parser.add_argument("--src_parquet", default=os.environ.get("SRC_PARQUET"))
    parser.add_argument("--video_root", default=os.environ.get("VIDEO_ROOT"))
    args = parser.parse_args()
    if not args.src_parquet or not args.video_root:
        parser.error("Set SRC_PARQUET and VIDEO_ROOT or pass --src_parquet and --video_root")
    video_root = os.path.abspath(args.video_root)
    os.makedirs(args.out_dir, exist_ok=True)

    src = pd.read_parquet(args.src_parquet)
    need = args.n_train + args.n_test
    picks = []
    for i in range(len(src)):
        v = src.iloc[i]["videos"][0]
        fname = v["video"].replace("file://", "")
        p = os.path.join(video_root, fname)
        if os.path.exists(p):
            picks.append((i, p))
            if len(picks) >= need:
                break
    assert len(picks) >= need, f"only {len(picks)} videos available, need {need}"

    rows = []
    for k, (idx, abs_path) in enumerate(picks):
        r = src.iloc[idx]
        try:
            frames = _decode_to_png_bytes(abs_path, args.max_frames, args.max_pixels)
        except Exception as e:
            print(f"[skip] decode failed for {abs_path}: {e}")
            continue
        n_frames = len(frames)
        if n_frames == 0:
            print(f"[skip] zero frames decoded for {abs_path}")
            continue

        split = "train" if k < args.n_train else "test"
        orig_extra = r["extra_info"]
        rows.append({
            "data_source": r["data_source"],
            "prompt": _rewrite_video_to_images(r["prompt"], n_frames),
            "images": frames,
            "ability": "video_qa",
            "reward_model": r["reward_model"],
            "extra_info": {
                "split": split,
                "index": k,
                "answer": orig_extra["answer"],
                "question": orig_extra["question"],
                "video_segment": list(map(float, orig_extra["video_segment"])),
                "need_tools_kwargs": True,
                "tools_kwargs": {
                    "crop_video": {
                        "create_kwargs": {"video_path": os.path.relpath(abs_path, video_root)},
                    },
                },
            },
        })
        if (k + 1) % 10 == 0:
            print(f"decoded {k + 1}/{need}")

    df = pd.DataFrame(rows)
    train_df = df[df["extra_info"].apply(lambda x: x["split"] == "train")]
    test_df = df[df["extra_info"].apply(lambda x: x["split"] == "test")]

    train_path = os.path.join(args.out_dir, f"train_{args.tag}.parquet")
    test_path = os.path.join(args.out_dir, f"test_{args.tag}.parquet")
    train_df.to_parquet(train_path)
    test_df.to_parquet(test_path)
    print(f"Saved train={len(train_df)}, test={len(test_df)} to {train_path}, {test_path}")
    print(f"max_frames={args.max_frames}, max_pixels={args.max_pixels}")


if __name__ == "__main__":
    main()
