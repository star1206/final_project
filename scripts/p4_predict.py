"""p4: evaluate a trained model on the held-out test videos, view one file, or render a demo.

1) Test evaluation (default)
       python scripts/p4_predict.py --exp baseline_mlp
   -> results/<exp>/test_windows.csv           prediction + confidence of every window
      results/<exp>/test_videos.csv            video-level prediction (mean of window probabilities)
      results/<exp>/test_confusion_windows.png
      results/<exp>/test_confusion_videos.png
      results/<exp>/test_metrics.json

2) One keypoint file in the 3D viewer (like the original baseline)
       python scripts/p4_predict.py --exp baseline_mlp --input data/processed/test/dance/xxx.npz

3) Demo video: original video + predicted label, confidence, class probabilities and a
   timeline; the frame border turns red while the prediction is wrong.
       python scripts/p4_predict.py --exp baseline_mlp --demo dance/xxx baseball/yyy taekwondo/zzz
   (items are <class>/<name> of test videos, see data/keypoint_index.csv; use --demo all for
   every test video)  -> results/<exp>/demo.mp4
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from common import (ROOT, data_dir, RESULTS_DIR, KEYPOINT_INDEX_CSV,
                    SEQ_LENGTH, load_labels, load_processed, load_raw_keypoints,
                    create_height_corrected_target, create_windows, save_confusion_matrix,
                    prepare_input)
from p3_train_mlp import load_model, predict_proba

FEAT = "pos"
NORM = "none"   # set from the checkpoint in main(); same input normalisation as training
DATASET_DIR = data_dir("dataset")      # set from the checkpoint ("data") in main()
PROCESSED_DIR = data_dir("processed")  # read from <dataset>/dataset_info.json in main()


# ----------------------------------------------------------------------------- evaluation
def evaluate_test(model, class_names, out_dir, device):
    X = np.load(DATASET_DIR / "X_test.npy")
    y = np.load(DATASET_DIR / "y_test.npy")
    if len(y) == 0:
        raise SystemExit("No test windows. Put test keypoints in data/test_keypoints/<class>/ "
                         "and rerun p1_2 and p2.")
    meta = pd.read_csv(DATASET_DIR / "meta.csv")
    meta = meta[meta["split"] == "test"].reset_index(drop=True)
    assert len(meta) == len(y), "meta.csv does not match X_test; rerun p2"

    probs = predict_proba(model, prepare_input(X, NORM, FEAT), device)
    meta["pred"] = probs.argmax(axis=1)
    meta["pred_class"] = [class_names[i] for i in meta["pred"]]
    meta["confidence"] = probs.max(axis=1).round(4)
    meta["correct"] = meta["pred"] == meta["label"]
    for i, c in enumerate(class_names):
        meta[f"p_{c}"] = probs[:, i].round(4)
    meta.to_csv(out_dir / "test_windows.csv", index=False, encoding="utf-8")

    videos = []
    for video, g in meta.groupby("video", sort=False):
        p = probs[g.index].mean(axis=0)
        videos.append({
            "class": g["class"].iloc[0], "video": video, "label": int(g["label"].iloc[0]),
            "pred": int(p.argmax()), "pred_class": class_names[int(p.argmax())],
            "confidence": round(float(p.max()), 4), "windows": len(g),
            "window_acc": round(float(g["correct"].mean()), 3),
            **{f"p_{c}": round(float(p[i]), 4) for i, c in enumerate(class_names)},
        })
    videos = pd.DataFrame(videos)
    videos["correct"] = videos["pred"] == videos["label"]
    videos.to_csv(out_dir / "test_videos.csv", index=False, encoding="utf-8")

    cm_w = save_confusion_matrix(meta["label"], meta["pred"], class_names,
                                 out_dir / "test_confusion_windows.png",
                                 f"{out_dir.name} - test windows")
    cm_v = save_confusion_matrix(videos["label"], videos["pred"], class_names,
                                 out_dir / "test_confusion_videos.png",
                                 f"{out_dir.name} - test videos")

    # most confused pair (off-diagonal maximum, windows)
    off = cm_w.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    metrics = {
        "window_acc": round(float(meta["correct"].mean()), 4),
        "video_acc": round(float(videos["correct"].mean()), 4),
        "per_class_window_acc": {c: round(float(cm_w[k, k] / max(cm_w[k].sum(), 1)), 4)
                                 for k, c in enumerate(class_names)},
        "most_confused": {"true": class_names[i], "pred": class_names[j], "windows": int(off[i, j])},
        "confusion_windows": cm_w.tolist(), "confusion_videos": cm_v.tolist(),
    }
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nTest window accuracy: {metrics['window_acc']:.3f}  ({len(meta)} windows)")
    print(f"Test video accuracy:  {metrics['video_acc']:.3f}  ({len(videos)} videos)")
    print(f"Most confused: true {class_names[i]} -> predicted {class_names[j]} ({off[i, j]} windows)")
    print("\nPer video:")
    print(videos[["class", "video", "pred_class", "confidence", "window_acc", "correct"]]
          .to_string(index=False))
    print(f"\nResults -> {out_dir.relative_to(ROOT)}")


# ----------------------------------------------------------------------------- single file
def load_motion(path):
    """Accept a processed npz (p1_2) or a raw keypoint npz (p1, preprocessed here)."""
    data = np.load(path, allow_pickle=True)
    if "motion" in data.files:
        return load_processed(path)
    motion, frames, visibility = load_raw_keypoints(path)
    return {"motion": create_height_corrected_target(motion), "frames": frames,
            "visibility": visibility}


def frame_probabilities(model, motion, n_classes, device, segments=None):
    """Per-row class probabilities: mean of all windows that cover the row (NaN if none)."""
    windows, starts = create_windows(motion, segments)
    if len(windows) == 0:
        raise ValueError(f"Fewer than {SEQ_LENGTH} detected frames.")
    probs = predict_proba(model, prepare_input(windows, NORM, FEAT), device)
    acc = np.zeros((len(motion), n_classes))
    cnt = np.zeros(len(motion))
    for p, s in zip(probs, starts):
        acc[s:s + SEQ_LENGTH] += p
        cnt[s:s + SEQ_LENGTH] += 1
    with np.errstate(invalid="ignore"):
        frame_probs = acc / cnt[:, None]
    frame_probs[cnt == 0] = np.nan
    return frame_probs, probs.mean(axis=0)


def view_single(model, class_names, path, device):
    sys.path.insert(0, str(ROOT))
    from utils.viser_test import PoseViser

    data = load_motion(path)
    _, video_probs = frame_probabilities(model, data["motion"], len(class_names), device,
                                         data.get("segment"))
    pred = int(video_probs.argmax())
    print(f"\nInput: {path}")
    for c, p in zip(class_names, video_probs):
        print(f"  {c}: {p:.4f}")
    print(f"Predicted action: {class_names[pred]}")

    vis = PoseViser(fps=30)
    vis.server.gui.add_text("Predicted Action", initial_value=class_names[pred], disabled=True)
    vis.server.gui.add_number("Confidence", initial_value=float(video_probs[pred]), disabled=True)
    vis.play_sequence(data["motion"])


# ----------------------------------------------------------------------------- demo video
OUT_W, OUT_H, OUT_FPS = 1280, 720, 30
VIDEO_W = 760                      # left: video, right: info panel
# class colours (BGR); no red/green because those mean wrong/correct
PALETTE = [(0, 150, 255), (235, 140, 40), (180, 80, 160), (40, 210, 240),
           (160, 160, 0), (180, 120, 255), (60, 100, 150), (200, 200, 200)]
GREEN, RED, WHITE, GRAY = (90, 200, 90), (60, 60, 235), (255, 255, 255), (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, text, org, scale=0.7, color=WHITE, thick=2):
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def fit(frame, w, h):
    fh, fw = frame.shape[:2]
    s = min(w / fw, h / fh)
    resized = cv2.resize(frame, (int(fw * s), int(fh * s)))
    canvas = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - resized.shape[0]) // 2, (w - resized.shape[1]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    return canvas


def title_card(class_names, seconds=2.0):
    img = np.full((OUT_H, OUT_W, 3), 30, np.uint8)
    put(img, "Classes", (80, 200), 1.4, WHITE, 3)
    for k, c in enumerate(class_names):
        y = 290 + k * 70
        cv2.rectangle(img, (80, y - 35), (125, y + 5), PALETTE[k % len(PALETTE)], -1)
        put(img, c, (150, y), 1.2, WHITE, 2)
    return [img] * int(seconds * OUT_FPS)


def render_clip(model, class_names, cls, name, video_path, data, writer, device):
    """Write one test video with overlays. Returns the video-level prediction."""
    n = len(class_names)
    gt = class_names.index(cls)
    frame_probs, video_probs = frame_probabilities(model, data["motion"], n, device,
                                                   data.get("segment"))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or OUT_FPS
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or (int(data["frames"].max()) + 1)

    # source frame -> nearest keypoint row in time (rows may be resampled to another fps).
    # A frame with no row within ~half a step (no pose / excluded) gets -1.
    times = np.asarray(data["times"] if "times" in data else data["frames"] / src_fps, float)
    src_t = np.arange(n_src) / src_fps
    j = np.clip(np.searchsorted(times, src_t), 1, len(times) - 1)
    j = np.where(np.abs(times[j - 1] - src_t) <= np.abs(times[j] - src_t), j - 1, j)
    step = np.median(np.diff(times)) if len(times) > 1 else 1 / src_fps
    tol = 0.6 * max(step, 1 / src_fps)
    row_for_src = np.where(np.abs(times[j] - src_t) <= tol, j, -1)

    # timeline: predicted class per source frame (-1 = no prediction)
    timeline = np.full(n_src, -1)
    for f, i in enumerate(row_for_src):
        if i >= 0 and not np.isnan(frame_probs[i, 0]):
            timeline[f] = int(frame_probs[i].argmax())
    tl_x0, tl_x1, tl_y = VIDEO_W + 30, OUT_W - 30, OUT_H - 90
    tl_w = tl_x1 - tl_x0
    strip = np.full((40, tl_w, 3), 60, np.uint8)
    for x in range(tl_w):
        k = timeline[min(int(x / tl_w * n_src), n_src - 1)]
        if k >= 0:
            strip[:22, x] = PALETTE[k % len(PALETTE)]
            strip[26:, x] = GREEN if k == gt else RED

    video_pred = int(video_probs.argmax())
    src_idx, written = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        canvas = np.full((OUT_H, OUT_W, 3), 30, np.uint8)
        canvas[:, :VIDEO_W] = fit(frame, VIDEO_W, OUT_H)

        i = int(row_for_src[src_idx]) if src_idx < n_src else -1
        probs = None if i < 0 or np.isnan(frame_probs[i, 0]) else frame_probs[i]
        x = VIDEO_W + 30
        put(canvas, f"True: {cls}", (x, 50), 0.8, GRAY)
        if probs is None:
            put(canvas, "Pred: - (no pose / excluded)", (x, 105), 1.0, GRAY, 2)
        else:
            k = int(probs.argmax())
            color = GREEN if k == gt else RED
            put(canvas, f"Pred: {class_names[k]}", (x, 105), 1.1, color, 3)
            put(canvas, f"confidence {probs[k]:.0%}", (x, 145), 0.8, color)
            if k != gt:
                cv2.rectangle(canvas, (3, 3), (VIDEO_W - 4, OUT_H - 4), RED, 8)
                put(canvas, "WRONG", (20, 60), 1.4, RED, 4)
            for c in range(n):   # probability bars
                y = 200 + c * 55
                put(canvas, class_names[c], (x, y), 0.65)
                cv2.rectangle(canvas, (x, y + 10), (x + 380, y + 32), (70, 70, 70), -1)
                cv2.rectangle(canvas, (x, y + 10), (x + int(380 * probs[c]), y + 32),
                              PALETTE[c % len(PALETTE)], -1)
                put(canvas, f"{probs[c]:.0%}", (x + 390, y + 30), 0.6)

        put(canvas, f"Whole video: {class_names[video_pred]} ({video_probs[video_pred]:.0%})",
            (x, tl_y - 50), 0.7, GREEN if video_pred == gt else RED)
        put(canvas, "timeline (top: prediction, bottom: correct/wrong)", (x, tl_y - 12), 0.5, GRAY, 1)
        canvas[tl_y:tl_y + 40, tl_x0:tl_x1] = strip
        cx = tl_x0 + int(src_idx / max(n_src - 1, 1) * (tl_w - 1))
        cv2.line(canvas, (cx, tl_y - 5), (cx, tl_y + 45), WHITE, 2)
        put(canvas, f"video id: {name[-11:]}", (x, OUT_H - 25), 0.5, GRAY, 1)   # cv2 cannot draw Hangul titles

        # resample source fps -> OUT_FPS
        target = int(round((src_idx + 1) * OUT_FPS / src_fps))
        while written < target:
            writer.write(canvas)
            written += 1
        src_idx += 1
    cap.release()
    return class_names[video_pred], float(video_probs[video_pred])


def make_demo(model, class_names, items, out_path, device):
    if not KEYPOINT_INDEX_CSV.exists():
        raise SystemExit(f"{KEYPOINT_INDEX_CSV} not found (created by p1).")
    index = pd.read_csv(KEYPOINT_INDEX_CSV, dtype=str)
    test_index = index[index["split"] == "test"]
    if items == ["all"]:
        items = [f"{r['class']}/{r['name']}" for _, r in test_index.iterrows()]

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS,
                             (OUT_W, OUT_H))
    for img in title_card(class_names):
        writer.write(img)

    for item in items:
        cls, _, name = item.partition("/")
        rows = test_index[(test_index["class"] == cls) & (test_index["name"] == name)]
        if rows.empty:
            print(f"[skip] {item}: not a test video in {KEYPOINT_INDEX_CSV.name}")
            continue
        video_path = Path(rows.iloc[0]["video_path"])
        video_path = video_path if video_path.is_absolute() else ROOT / video_path
        proc = PROCESSED_DIR / "test" / cls / f"{name}.npz"
        if not video_path.exists() or not proc.exists():
            print(f"[skip] {item}: missing {video_path if not video_path.exists() else proc}")
            continue
        pred, conf = render_clip(model, class_names, cls, name, video_path,
                                 load_processed(proc), writer, device)
        print(f"  {item}: video-level {pred} ({conf:.0%})")
    writer.release()
    print(f"\nDemo -> {out_path.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="baseline_mlp")
    parser.add_argument("--input", help="one keypoint .npz to view in the 3D viewer")
    parser.add_argument("--demo", nargs="+", help="<class>/<name> of test videos, or 'all'")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.exp, device)
    global NORM, FEAT, DATASET_DIR, PROCESSED_DIR
    NORM = ckpt.get("norm", "none")
    FEAT = ckpt.get("feat", "pos")
    DATASET_DIR = data_dir(ckpt.get("data", "dataset"))
    info = DATASET_DIR / "dataset_info.json"
    if info.exists():
        with open(info, encoding="utf-8") as f:
            PROCESSED_DIR = data_dir(json.load(f)["processed"])
    class_names = [c for c, _ in sorted(ckpt["labels"].items(), key=lambda kv: kv[1])]
    out_dir = RESULTS_DIR / args.exp
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        view_single(model, class_names, args.input, device)
    elif args.demo:
        make_demo(model, class_names, args.demo, out_dir / "demo.mp4", device)
    else:
        if load_labels(DATASET_DIR)[1] != class_names:
            raise SystemExit("labels.json differs from the model's labels; rerun p3.")
        evaluate_test(model, class_names, out_dir, device)


if __name__ == "__main__":
    main()
