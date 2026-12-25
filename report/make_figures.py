"""Figures for the report (section 01 Dataset). Needs the downloaded videos in data/raw_videos.

    python report/make_figures.py
-> report/assets/*.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import parse_time_ranges  # noqa: E402

VID = ROOT / "data" / "raw_videos"
OUT = ROOT / "report" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

mp_pose = mp.solutions.pose
CONN = mp_pose.POSE_CONNECTIONS
BLUE = (192, 112, 0)        # BGR of template blue 0070C0
RED = (40, 40, 220)
GREEN = (60, 170, 60)


def find(vid_id):
    hits = list(VID.rglob(f"*{vid_id}.mp4"))
    if not hits:
        raise FileNotFoundError(vid_id)
    return hits[0]


def imwrite(path, img):
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(path))


def frame_with_pose(vid_id, t, warmup=2.0, color=BLUE):
    """Frame at t seconds with the 2D landmarks MediaPipe tracks in video mode
    (run from t-warmup so the tracker is in the same state as in p1)."""
    cap = cv2.VideoCapture(str(find(vid_id)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    start = max(0, int((t - warmup) * fps))
    target = int(t * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    res, frame = None, None
    with mp_pose.Pose(model_complexity=2, static_image_mode=False) as pose:
        for _ in range(start, target + 1):
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    img = frame.copy()
    h, w = img.shape[:2]
    th = max(2, w // 180)
    if res is not None and res.pose_landmarks:
        pts = [(int(l.x * w), int(l.y * h)) for l in res.pose_landmarks.landmark]
        for a, b in CONN:
            cv2.line(img, pts[a], pts[b], color, th + 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, th + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, p, th + 2, color, 1, cv2.LINE_AA)
    return img


def plain_frame(vid_id, t):
    cap = cv2.VideoCapture(str(find(vid_id)))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame


def crop_to(img, aspect):
    """Center-crop to width/height = aspect."""
    h, w = img.shape[:2]
    if w / h > aspect:
        nw = int(h * aspect)
        x = (w - nw) // 2
        return img[:, x:x + nw]
    nh = int(w / aspect)
    y = (h - nh) // 2
    return img[y:y + nh]


def class_examples():
    # (file, video id, seconds) chosen from the contact sheets
    for name, vid, t in [("ex_baseball", "pT1-hxoraqs", 12.0),
                         ("ex_taekwondo", "FKAjfdRjy9M", 20.0),
                         ("ex_dance", "4WPjpfNBbT8", 10.0)]:
        img = crop_to(frame_with_pose(vid, t), 3 / 4)
        imwrite(OUT / f"{name}.png", cv2.resize(img, (540, 720), interpolation=cv2.INTER_AREA))


def wrong_person():
    for name, vid, t in [("wrong_X3c", "X3cHQHJwZLA", 4.0),
                         ("wrong_pkAM", "pkAMjIyeEFA", 2.0)]:
        img = frame_with_pose(vid, t, color=RED)
        h, w = img.shape[:2]
        s = 720 / h
        imwrite(OUT / f"{name}.png", cv2.resize(img, (int(w * s), 720), interpolation=cv2.INTER_AREA))


def exclusion_strip():
    """r2iFxoivzk0: thumbnails of kept vs excluded scenes + a timeline of the exclude ranges."""
    src = pd.read_csv(ROOT / "data" / "sources.csv", dtype=str).fillna("")
    row = src[src["source"].str.contains("r2iFxoivzk0")].iloc[0]
    ranges = parse_time_ranges(row["exclude"])
    cap = cv2.VideoCapture(str(find("r2iFxoivzk0")))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    picks = [(1, "설명"), (7, ""), (14, "다른 경기 영상"), (22, ""),
             (27, "발 클로즈업"), (41, ""), (45, "설명"), (53, "")]
    tw, th = 240, 400
    pad = 14
    W = len(picks) * tw + (len(picks) + 1) * pad
    H = th + 2 * pad + 90
    canvas = np.full((H, W, 3), 255, np.uint8)
    for k, (t, _) in enumerate(picks):
        img = cv2.resize(crop_to(plain_frame("r2iFxoivzk0", t), tw / th), (tw, th),
                         interpolation=cv2.INTER_AREA)
        excluded = any(a <= t < b for a, b in ranges)
        if excluded:
            img = (img * 0.45 + 255 * 0.55).astype(np.uint8)
        x = pad + k * (tw + pad)
        canvas[pad:pad + th, x:x + tw] = img
        cv2.rectangle(canvas, (x, pad), (x + tw - 1, pad + th - 1), RED if excluded else GREEN, 6)
    # timeline
    y0, y1 = pad + th + 30, pad + th + 60
    x0, x1 = pad, W - pad
    cv2.rectangle(canvas, (x0, y0), (x1, y1), GREEN, -1)
    for a, b in ranges:
        b = min(b, dur)
        cv2.rectangle(canvas, (x0 + int(a / dur * (x1 - x0)), y0),
                      (x0 + int(b / dur * (x1 - x0)), y1), RED, -1)
    for k, (t, _) in enumerate(picks):   # tick from each thumbnail to its time
        cx = pad + k * (tw + pad) + tw // 2
        tx = x0 + int(t / dur * (x1 - x0))
        cv2.line(canvas, (cx, pad + th), (tx, y0), (120, 120, 120), 2, cv2.LINE_AA)
    imwrite(OUT / "exclude_r2iF.png", canvas)
    print("r2iF duration", round(dur, 1), "ranges", ranges)


if __name__ == "__main__":
    class_examples()
    wrong_person()
    exclusion_strip()
    print("done ->", OUT)
