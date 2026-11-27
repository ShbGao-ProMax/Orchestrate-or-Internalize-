import os
import argparse
import pandas as pd



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=os.path.join(os.path.dirname(__file__), "data"))
    parser.add_argument("--n_train", type=int, default=60)
    parser.add_argument("--n_test", type=int, default=12)
    parser.add_argument("--max_frames", type=int, default=32, help="cap video frames for smoke test")
    parser.add_argument("--max_pixels", type=int, default=128 * 28 * 28, help="per-frame pixel cap")
    parser.add_argument("--src_parquet", default=os.environ.get("SRC_PARQUET"))
    parser.add_argument("--video_root", default=os.environ.get("VIDEO_ROOT"))
    args = parser.parse_args()
    if not args.src_parquet or not args.video_root:
        parser.error("Set SRC_PARQUET and VIDEO_ROOT or pass --src_parquet and --video_root")
    video_root = os.path.abspath(args.video_root)
    os.makedirs(args.out_dir, exist_ok=True)

    src = pd.read_parquet(args.src_parquet)

    sizes = []
    for i in range(len(src)):
        v = src.iloc[i]["videos"][0]
        fname = v["video"].replace("file://", "")
        p = os.path.join(video_root, fname)
        if os.path.exists(p):
            sizes.append((os.path.getsize(p), i, p))
    sizes.sort()
    need = args.n_train + args.n_test
    assert len(sizes) >= need, f"only {len(sizes)} videos available, need {need}"

    rows = []
    for k, (_, idx, abs_path) in enumerate(sizes[:need]):
        r = src.iloc[idx]
        new_video = {
            "type": "video",
            "video": os.path.relpath(abs_path, video_root),
            "fps": 1,
            "min_frames": 1,
            "max_frames": args.max_frames,
            "max_pixels": args.max_pixels,
        }
        split = "train" if k < args.n_train else "test"
        rows.append({
            "data_source": r["data_source"],
            "prompt": r["prompt"],
            "videos": [new_video],
            "ability": "video_qa",
            "reward_model": r["reward_model"],
            "extra_info": {
                "split": split,
                "index": k,
                "answer": r["extra_info"]["answer"],
                "question": r["extra_info"]["question"],
            },
        })

    df = pd.DataFrame(rows)
    train_df = df[df["extra_info"].apply(lambda x: x["split"] == "train")]
    test_df = df[df["extra_info"].apply(lambda x: x["split"] == "test")]

    train_df.to_parquet(os.path.join(args.out_dir, "train.parquet"))
    test_df.to_parquet(os.path.join(args.out_dir, "test.parquet"))
    print(f"Saved train={len(train_df)}, test={len(test_df)} to {args.out_dir}")
    print(f"max_frames={args.max_frames}, max_pixels={args.max_pixels}")
    biggest_kb = sizes[need - 1][0] / 1024
    print(f"largest picked video: {biggest_kb:.0f} KB")


if __name__ == "__main__":
    main()
