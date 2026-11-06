"""Sample lossless PNG frames from videos listed in a CSV manifest.
Input columns: video_path,label,source_video,identity.
"""
from __future__ import annotations
import argparse, csv, hashlib, re
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

def safe_key(value: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")[:48] or "video"
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
    return f"{readable}_{digest}"

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/frames"))
    parser.add_argument("--interval-seconds", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=20)
    args = parser.parse_args()
    if args.interval_seconds <= 0 or args.max_frames < 1:
        parser.error("interval-seconds and max-frames must be positive")
    source_manifest = args.manifest.resolve()
    output_dir = args.output.resolve()
    frames_dir = output_dir / "images"
    frames_dir.mkdir(parents=True, exist_ok=True)
    output_manifest = output_dir / "frames.csv"
    with source_manifest.open("r", newline="", encoding="utf-8-sig") as src, output_manifest.open("w", newline="", encoding="utf-8") as out:
        reader = csv.DictReader(src)
        required = {"video_path", "label", "source_video", "identity"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            parser.error("manifest must contain video_path,label,source_video,identity")
        writer = csv.DictWriter(out, fieldnames=["path", "label", "source_video", "identity"])
        writer.writeheader()
        total = 0
        for row_num, row in enumerate(reader, start=2):
            raw = Path(row["video_path"].strip())
            video = raw if raw.is_absolute() else source_manifest.parent / raw
            if not video.is_file():
                raise FileNotFoundError(f"Missing video at {source_manifest}:{row_num}: {video}")
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                raise RuntimeError(f"Could not decode video: {video}")
            fps, frame_count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not np.isfinite(fps) or fps <= 0 or frame_count <= 0:
                cap.release()
                raise RuntimeError(f"Invalid FPS/frame count for {video}")
            stride = max(1, round(fps * args.interval_seconds))
            # File-specific key avoids overwrites between source and manipulated variants.
            key = safe_key(str(video.resolve()))
            saved = 0
            for frame_idx in range(0, frame_count, stride):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, bgr = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image_path = frames_dir / f"{key}_{frame_idx:08d}.png"
                Image.fromarray(rgb, mode="RGB").save(image_path, format="PNG", optimize=False)
                writer.writerow({"path": str(image_path), "label": row["label"].strip(), "source_video": row["source_video"].strip(), "identity": row["identity"].strip()})
                saved += 1
                total += 1
                if saved >= args.max_frames:
                    break
            cap.release()
            print(f"{video.name}: {saved} frames sampled")
    print(f"Wrote {total} frames to {output_manifest}")

if __name__ == "__main__":
    main()