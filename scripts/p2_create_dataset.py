"""p2: cut processed motion into windows and split train / val BY VIDEO; build the test set.

Input   data/processed/trainval/<class>/*.npz, data/processed/test/<class>/*.npz  (p1_2)
Output  data/dataset/
            X_train.npy, y_train.npy, X_val.npy, y_val.npy, X_test.npy, y_test.npy
                X: (N, SEQ_LENGTH, 99) float32  = 30 frames x (33 landmarks * xyz)
            meta.csv      one row per window: split, class, video, start/end frame
                          (used to find which clip of which video was misclassified)
            split.json    which videos went to train / val / test
            labels.json   {class_name: id}, ids follow the sorted folder names

Usage
    python scripts/p2_create_dataset.py
    python scripts/p2_create_dataset.py --src processed_fps30 --out dataset_fps30   # experiment E2
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import (ROOT, data_dir, SEQ_LENGTH, STRIDE, class_files,
                    load_processed, create_windows)

VAL_RATIO = 0.2
SEED = 42
MIN_VIDEOS_PER_CLASS = 5   # course requirement


def split_video_paths(paths, rng):
    """Split by video, not by individual window."""
    paths = list(paths)
    rng.shuffle(paths)
    if len(paths) < 2:
        raise ValueError("Each class needs at least two videos for train/validation splitting.")
    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def windows_of(path, label, cls, split, X, y, meta):
    data = load_processed(path)
    windows, starts = create_windows(data["motion"], data.get("segment"))
    if len(windows) == 0:
        print(f"    [skip] shorter than {SEQ_LENGTH} detected frames: {path.name}")
        return 0
    frames = data["frames"]
    X.append(windows)
    y.extend([label] * len(windows))
    for i, s in enumerate(starts):
        meta.append({
            "split": split, "class": cls, "label": label, "video": path.stem,
            "window": i, "start_idx": s,
            "start_frame": int(frames[s]), "end_frame": int(frames[s + SEQ_LENGTH - 1]),
        })
    return len(windows)


def build_dataset(src="processed", out="dataset"):
    PROCESSED_DIR, DATASET_DIR = data_dir(src), data_dir(out)
    rng = np.random.default_rng(SEED)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    trainval = class_files(PROCESSED_DIR / "trainval", "*.npz")
    if not trainval:
        raise RuntimeError(f"No class folders in {PROCESSED_DIR / 'trainval'} (run p1_2 first)")
    labels = {cls: i for i, cls in enumerate(trainval)}

    data = {s: ([], [], []) for s in ("train", "val", "test")}   # X list, y list, meta list
    split_videos = {s: {} for s in data}

    for cls, paths in trainval.items():
        # videos fully excluded in sources.csv (or too short) give no windows: drop them
        # before splitting so they can never become the only validation video
        usable = []
        for p in paths:
            d = load_processed(p)
            if len(create_windows(d["motion"], d.get("segment"))[0]):
                usable.append(p)
            else:
                print(f"[skip] {cls}/{p.stem}: no windows (excluded or too short)")
        paths = usable
        if len(paths) < MIN_VIDEOS_PER_CLASS:
            print(f"[warn] class '{cls}' has {len(paths)} videos (< {MIN_VIDEOS_PER_CLASS})")
        train_paths, val_paths = split_video_paths(paths, rng)
        print(f"\nClass {labels[cls]}: {cls}")
        for split, selected in (("train", train_paths), ("val", val_paths)):
            n = sum(windows_of(p, labels[cls], cls, split, *data[split]) for p in selected)
            split_videos[split][cls] = sorted(p.stem for p in selected)
            print(f"  {split:5s}: {len(selected)} videos, {n} windows")

    test = class_files(PROCESSED_DIR / "test", "*.npz")
    unknown = sorted(set(test) - set(labels))
    if unknown:
        raise RuntimeError(f"Test classes not in training data: {unknown}")
    for cls, paths in test.items():
        n = sum(windows_of(p, labels[cls], cls, "test", *data["test"]) for p in paths)
        split_videos["test"][cls] = sorted(p.stem for p in paths)
        print(f"  test : {cls}: {len(paths)} videos, {n} windows")
    if not test:
        print("\n[warn] no test videos found (data/test_keypoints/<class>/)")

    # a video must never appear in two splits
    seen = {}
    for split, per_class in split_videos.items():
        for cls, videos in per_class.items():
            for v in videos:
                key = (cls, v)
                if key in seen:
                    raise RuntimeError(f"Video {key} is in both {seen[key]} and {split}")
                seen[key] = split

    meta_all = []
    print()
    for split, (X, y, meta) in data.items():
        X = (np.concatenate(X).astype(np.float32) if X
             else np.zeros((0, SEQ_LENGTH, 99), np.float32))
        y = np.asarray(y, dtype=np.int64)
        np.save(DATASET_DIR / f"X_{split}.npy", X)
        np.save(DATASET_DIR / f"y_{split}.npy", y)
        meta_all.extend(meta)
        counts = np.bincount(y, minlength=len(labels)) if len(y) else []
        print(f"X_{split}: {X.shape}  windows per class: {list(counts)}")

    if len(np.load(DATASET_DIR / "y_train.npy")) == 0 or len(np.load(DATASET_DIR / "y_val.npy")) == 0:
        raise RuntimeError("No valid training or validation windows were created.")

    pd.DataFrame(meta_all).to_csv(DATASET_DIR / "meta.csv", index=False, encoding="utf-8")
    with open(DATASET_DIR / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_videos, f, indent=2, ensure_ascii=False)
    with open(DATASET_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    with open(DATASET_DIR / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump({"processed": src, "seq_length": SEQ_LENGTH, "stride": STRIDE,
                   "val_ratio": VAL_RATIO, "seed": SEED}, f, indent=2)

    print(f"Labels: {labels}")
    print(f"Saved -> {DATASET_DIR.relative_to(ROOT)}  (SEQ_LENGTH={SEQ_LENGTH}, STRIDE={STRIDE})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="processed", help="input folder under data/ (p1_2 output)")
    parser.add_argument("--out", default="dataset", help="output folder under data/")
    a = parser.parse_args()
    build_dataset(a.src, a.out)
