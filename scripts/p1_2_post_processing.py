"""p1_2: preprocess raw keypoints of every class folder.

Input
    data/raw_keypoints/<class>/*.npz     (trainval)
    data/test_keypoints/<class>/*.npz    (test)
Output
    data/processed/<split>/<class>/<name>.npz   with arrays
        motion      (T, 33, 3)  height-corrected (create_height_corrected_target in common.py)
        frames      (T,)        original video frame number of each row
        visibility  (T, 33)
        segment     (T,)        contiguous-part id; windows never cross a segment boundary

Steps
    1) drop frames inside the 'exclude' time ranges of data/sources.csv
       (scenes unrelated to the action: talking, picking up the ball, walking away, text only)
    2) height correction
    3) new segment wherever the frame number jumps by more than MAX_FRAME_GAP
       (excluded range or long detection loss)
    4) (optional, --fps) resample every video to the same frame rate by linear interpolation
       in time, segment by segment, so a 30-frame window always covers the same duration
       (adds 'times' in seconds)

Usage
    python scripts/p1_2_post_processing.py
    python scripts/p1_2_post_processing.py --fps 30 --out processed_fps30   # experiment E2
    python scripts/p1_2_post_processing.py --unity                       # also write Unity CSVs
    python scripts/p1_2_post_processing.py --show data/processed/test/dance/xxx.npz   # 3D viewer
"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

from pathlib import Path

from common import (ROOT, KEYPOINT_DIRS, SOURCES_CSV, KEYPOINT_INDEX_CSV,
                    data_dir, resample_motion, class_files, load_raw_keypoints, load_processed,
                    create_height_corrected_target, parse_time_ranges, exclude_mask, segment_ids)


def load_excludes():
    """{keypoint file (posix, relative to ROOT): (time ranges, fps)} from sources.csv 'exclude'."""
    if not (SOURCES_CSV.exists() and KEYPOINT_INDEX_CSV.exists()):
        return {}
    sources = pd.read_csv(SOURCES_CSV, dtype=str).fillna("")
    if "exclude" not in sources:
        sources["exclude"] = ""
    index = pd.read_csv(KEYPOINT_INDEX_CSV, dtype=str).fillna("")
    merged = index.merge(sources[["source", "exclude"]], on="source", how="left").fillna("")
    out = {}
    for _, r in merged.iterrows():
        out[Path(r["keypoints"]).as_posix()] = (parse_time_ranges(r["exclude"]), float(r["fps"]))
    return out


def export_unity_csv(motion, output_path):
    """motion: (T, 33, 3) -> Unity-compatible CSV (frame, landmark, x, y, z, visibility)."""
    T, n_landmarks, _ = motion.shape
    df = pd.DataFrame({
        "frame": np.repeat(np.arange(T), n_landmarks),
        "landmark": np.tile(np.arange(n_landmarks), T),
        "x": motion[:, :, 0].ravel(),
        "y": motion[:, :, 1].ravel(),
        "z": motion[:, :, 2].ravel(),
        "visibility": 1.0,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"    Unity CSV -> {output_path.relative_to(ROOT)}")


def show(path):
    sys.path.insert(0, str(ROOT))
    from utils.viser_test import PoseViser

    motion = load_processed(path)["motion"]
    print(f"Showing {path}  {motion.shape}")
    PoseViser(fps=30).play_sequence(motion)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unity", action="store_true", help="also export Unity CSV files")
    parser.add_argument("--show", help="play one processed .npz in the 3D viewer and exit")
    parser.add_argument("--fps", type=float, default=0,
                        help="resample every video to this frame rate (0 = keep original)")
    parser.add_argument("--out", default="processed", help="output folder name under data/")
    args = parser.parse_args()
    PROCESSED_DIR = data_dir(args.out)

    if args.show:
        show(args.show)
        return

    excludes = load_excludes()
    total = 0
    for split, base in KEYPOINT_DIRS.items():
        out_root = PROCESSED_DIR / split
        if out_root.exists():
            shutil.rmtree(out_root)   # rebuild so deleted videos do not linger

        for cls, paths in class_files(base, "*.npz").items():
            print(f"\n[{split}/{cls}] {len(paths)} files")
            for path in paths:
                motion, frames, visibility = load_raw_keypoints(path)
                if len(motion) == 0:
                    print(f"    [skip] no pose detected: {path.name}")
                    continue

                note = ""
                key = path.relative_to(ROOT).as_posix()
                ranges, fps = excludes.get(key, ([], 30.0))
                if ranges:
                    keep = ~exclude_mask(frames, fps, ranges)
                    note = f", excluded {int((~keep).sum())} frames {ranges}"
                    motion, frames, visibility = motion[keep], frames[keep], visibility[keep]

                target = create_height_corrected_target(motion)
                segment = segment_ids(frames)
                data = {"motion": target.astype(np.float32), "frames": frames,
                        "visibility": visibility, "segment": segment,
                        "times": frames / fps}
                if args.fps:
                    n_before = len(target)
                    data = resample_motion(data, fps, args.fps)
                    target, segment = data["motion"], data["segment"]
                    note += f", {fps:g} fps -> {args.fps:g} fps ({n_before} -> {len(target)} rows)"
                out_path = out_root / cls / f"{path.stem}.npz"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(out_path, **data)
                print(f"    {path.name}: {target.shape}, {segment.max() + 1 if len(segment) else 0}"
                      f" segment(s){note}")
                total += 1

                if args.unity:
                    export_unity_csv(target, out_root / cls / f"{path.stem}_target.csv")

    if total == 0:
        print(f"\nNo keypoints found. Expected class folders in "
              f"{os.path.relpath(KEYPOINT_DIRS['trainval'], ROOT)} and "
              f"{os.path.relpath(KEYPOINT_DIRS['test'], ROOT)} (run p1 first).")
    else:
        print(f"\nDone: {total} files -> {PROCESSED_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
