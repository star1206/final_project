"""p1: download / read videos listed in data/sources.csv and extract MediaPipe 3D keypoints.

data/sources.csv columns
    class    label name, also the folder name (e.g. baseball, taekwondo, dance)
    split    trainval | test   (test videos go to data/test_keypoints and are never trained on)
    source   YouTube URL, or a local video path (absolute or relative to the project root)
    name     (optional) file name to use; default = YouTube title / local file name
    + any other columns (performer, place, note ...) are kept only for the report

Outputs
    data/raw_videos/<split>/<class>/<name>.mp4   (downloaded videos, not committed)
    data/raw_keypoints/<class>/<name>.npz        (trainval)
    data/test_keypoints/<class>/<name>.npz       (test)
    data/keypoint_index.csv                      (frames, detection rate, video path per video)

Usage
    python scripts/p1_create_raw_keypoints.py             # skip videos already extracted
    python scripts/p1_create_raw_keypoints.py --overwrite
"""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from common import (ROOT, SOURCES_CSV, KEYPOINT_INDEX_CSV, RAW_VIDEO_DIR, KEYPOINT_DIRS,
                    SPLITS, safe_name)


MAX_HEIGHT = 720   # MediaPipe downsizes internally; 720p is enough and downloads faster


def pick_stream(yt):
    """YouTube no longer serves progressive (video+audio) streams for most Shorts, so take a
    video-only H.264 mp4 (audio is not needed; OpenCV may not decode AV1/VP9)."""
    def height(s):
        return int(s.resolution[:-1]) if s.resolution else 0

    candidates = [s for s in yt.streams.filter(file_extension="mp4", only_video=True)
                  if s.video_codec and s.video_codec.startswith("avc1")]
    small = [s for s in candidates if height(s) <= MAX_HEIGHT]
    pool = small or candidates
    if pool:
        return max(pool, key=height)
    stream = yt.streams.get_highest_resolution()
    if stream is None:
        raise RuntimeError("no downloadable mp4 stream")
    return stream


def download_youtube(url, out_dir, name=None):
    from pytubefix import YouTube

    yt = YouTube(url)
    info = {"title": yt.title, "uploader": yt.author, "channel_id": yt.channel_id}
    # video id keeps names unique even when titles repeat (e.g. "#shorts")
    name = safe_name(name or f"{safe_name(yt.title, 50)}_{yt.video_id}")
    path = out_dir / f"{name}.mp4"
    if path.exists():
        print(f"  video exists, skip download: {path.name}")
        return path, name, info

    out_dir.mkdir(parents=True, exist_ok=True)
    stream = pick_stream(yt)
    stream.download(output_path=str(out_dir), filename=path.name)
    print(f"  downloaded -> {path.relative_to(ROOT)}  (uploader: {yt.author})")
    return path, name, info


def extract_3d_keypoints(video_path, out_path):
    """Run BlazePose on every frame and save (frame, landmark, x, y, z, visibility) rows.

    A new Pose object is created per video so tracking state never leaks between videos.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    rows = []
    frame_idx = 0
    detected = 0
    with mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                detected += 1
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    # world landmarks: metres, origin at the hips; y flipped so up is +
                    rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])
            frame_idx += 1
    cap.release()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=np.asarray(rows, dtype=np.float64).reshape(-1, 6))
    rate = detected / max(frame_idx, 1)
    print(f"  keypoints -> {out_path.relative_to(ROOT)}  "
          f"({detected}/{frame_idx} frames with a pose, {rate:.0%})")
    return {"fps": fps, "frames": frame_idx, "detected": detected, "detection_rate": round(rate, 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true", help="re-extract existing keypoints")
    args = parser.parse_args()

    if not SOURCES_CSV.exists():
        raise SystemExit(f"Create {SOURCES_CSV} first (columns: class,split,source[,name,...])")

    sources = pd.read_csv(SOURCES_CSV, dtype=str).fillna("")
    sources = sources[sources["source"].str.strip() != ""]
    bad = sorted(set(sources["split"]) - set(SPLITS))
    if bad:
        raise SystemExit(f"Unknown split value(s) {bad}; use one of {SPLITS}")

    old_index = (pd.read_csv(KEYPOINT_INDEX_CSV, dtype=str).fillna("")
                 if KEYPOINT_INDEX_CSV.exists() else pd.DataFrame())
    index_rows = {}
    if len(old_index):
        for _, r in old_index.iterrows():
            if r["source"] in set(sources["source"]):
                index_rows[r["source"]] = r.to_dict()
            elif (ROOT / r["keypoints"]).exists():
                print(f"[warn] {r['keypoints']} is no longer in sources.csv; delete it so "
                      f"p1_2 does not use it")

    for _, row in sources.iterrows():
        cls, split, source = row["class"].strip(), row["split"].strip(), row["source"].strip()
        given_name = row.get("name", "").strip() or None
        print(f"\n[{split}/{cls}] {source}")

        info = {"title": "", "uploader": "self-filmed / local", "channel_id": ""}
        try:
            if source.startswith("http"):
                video_path, name, info = download_youtube(
                    source, RAW_VIDEO_DIR / split / cls, given_name)
            else:
                video_path = Path(source)
                if not video_path.is_absolute():
                    video_path = ROOT / video_path
                name = safe_name(given_name or video_path.stem)

            out_path = KEYPOINT_DIRS[split] / cls / f"{name}.npz"
            if out_path.exists() and not args.overwrite and source in index_rows:
                print(f"  keypoints exist, skip: {out_path.relative_to(ROOT)}")
                continue

            stats = extract_3d_keypoints(video_path, out_path)
        except Exception as e:  # keep going with the other videos
            print(f"  [error] {type(e).__name__}: {e}")
            continue

        index_rows[source] = {
            "class": cls, "split": split, "name": name, "source": source,
            "video_path": str(video_path.relative_to(ROOT) if video_path.is_relative_to(ROOT)
                              else video_path),
            "keypoints": str(out_path.relative_to(ROOT)),
            **info,
            **stats,
        }

    index = pd.DataFrame(index_rows.values())
    if len(index):
        index = index.sort_values(["split", "class", "name"])
        index.to_csv(KEYPOINT_INDEX_CSV, index=False, encoding="utf-8")
        print(f"\nIndex -> {KEYPOINT_INDEX_CSV.relative_to(ROOT)}")
        print(index.groupby(["split", "class"]).size().rename("videos").to_string())


if __name__ == "__main__":
    main()
