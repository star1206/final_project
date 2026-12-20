"""Helper for labelling: one image per video with a frame every --step seconds.

Each thumbnail shows its time and whether MediaPipe found a pose in that frame
(green "pose" / red "NO POSE"). Use the sheets to decide the 'exclude' time ranges in
data/sources.csv (scenes unrelated to the action).

Output: data/raw_videos/contact_sheets/<split>_<class>_<name>.jpg  (video frames: NOT committed)

Usage
    python scripts/make_contact_sheets.py
    python scripts/make_contact_sheets.py --step 0.5
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import ROOT, KEYPOINT_INDEX_CSV, RAW_VIDEO_DIR, load_raw_keypoints

THUMB_H, COLS = 240, 10


def sheet(video_path, detected_frames, step):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    thumbs = []
    for f in np.arange(0, n, step * fps).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok:
            break
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * THUMB_H / h), THUMB_H))
        found = int(f) in detected_frames
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, f"{f / fps:.1f}s", (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "pose" if found else "NO POSE", (img.shape[1] - 90, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 200, 90) if found else (60, 60, 235),
                    2, cv2.LINE_AA)
        thumbs.append(img)
    cap.release()
    if not thumbs:
        return None
    tw = max(t.shape[1] for t in thumbs)
    thumbs = [cv2.copyMakeBorder(t, 2, 2, 2, 2 + tw - t.shape[1], cv2.BORDER_CONSTANT) for t in thumbs]
    while len(thumbs) % COLS:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i:i + COLS]) for i in range(0, len(thumbs), COLS)]
    return np.vstack(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=float, default=1.0, help="seconds between thumbnails")
    args = parser.parse_args()

    out_dir = RAW_VIDEO_DIR / "contact_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(KEYPOINT_INDEX_CSV, dtype=str).fillna("")
    for _, r in index.iterrows():
        video = Path(r["video_path"])
        video = video if video.is_absolute() else ROOT / video
        _, frames, _ = load_raw_keypoints(ROOT / r["keypoints"])
        img = sheet(video, set(frames.tolist()), args.step)
        if img is None:
            print(f"[skip] cannot read {video}")
            continue
        out = out_dir / f"{r['split']}_{r['class']}_{r['name']}.jpg"
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        buf.tofile(str(out))   # works with non-ASCII paths on Windows
        print(f"{out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
