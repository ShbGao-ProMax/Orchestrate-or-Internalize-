"""Resolve portable sample video references for a local training run."""
import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def resolve_samples(data_dir, video_root, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        source = data_dir / f"{split}.parquet"
        target = output_dir / source.name
        if source.resolve() == target.resolve():
            raise ValueError("Choose a separate output directory for resolved samples")
        table = pq.read_table(source)
        videos = table.column("videos").to_pylist()
        for group in videos:
            for video in group or []:
                reference = video["video"].removeprefix("file://")
                path = (video_root / reference).resolve(strict=True)
                video["video"] = "file://" + path.as_posix()
        field = table.schema.field("videos")
        table = table.set_column(table.schema.get_field_index("videos"), field, pa.array(videos, type=field.type))
        pq.write_table(table, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("video_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    resolve_samples(args.data_dir, args.video_root, args.output_dir)

