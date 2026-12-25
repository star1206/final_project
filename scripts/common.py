"""Paths, settings and helpers shared by p1 ~ p4.

Folder layout (class folders decide the labels):

    data/sources.csv                          video list (class, split, source URL or file)
    data/raw_videos/<split>/<class>/*.mp4     downloaded videos (NOT committed)
    data/raw_keypoints/<class>/*.npz          train/val keypoints   (p1)
    data/test_keypoints/<class>/*.npz         test keypoints        (p1)
    data/keypoint_index.csv                   one row per extracted video (p1)
    data/processed/<split>/<class>/*.npz      preprocessed motion   (p1_2)
    data/dataset/                             windows + labels      (p2)
    checkpoints/<exp>.pth                     trained model         (p3)
    results/<exp>/                            curves, metrics, confusion matrices, demo (p3, p4)
"""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SOURCES_CSV = DATA_DIR / "sources.csv"
KEYPOINT_INDEX_CSV = DATA_DIR / "keypoint_index.csv"
RAW_VIDEO_DIR = DATA_DIR / "raw_videos"
RAW_KEYPOINT_DIR = DATA_DIR / "raw_keypoints"
TEST_KEYPOINT_DIR = DATA_DIR / "test_keypoints"
PROCESSED_DIR = DATA_DIR / "processed"
DATASET_DIR = DATA_DIR / "dataset"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

# "trainval" videos are split into train/val by p2; "test" videos are never used for training.
SPLITS = ("trainval", "test")
KEYPOINT_DIRS = {"trainval": RAW_KEYPOINT_DIR, "test": TEST_KEYPOINT_DIR}

N_LANDMARKS = 33
SEQ_LENGTH = 30   # frames per window (~1 s at 30 fps)
STRIDE = 15       # window step (50 % overlap)

KEYPOINT_COLUMNS = ["frame", "landmark", "x", "y", "z", "visibility"]


def safe_name(text, max_len=80):
    """Make a string safe to use as a Windows file name."""
    name = re.sub(r'[\\/:*?"<>|#%&{}$!\'@+`=,;\[\]]', "", str(text))
    name = re.sub(r"\s+", "_", name.strip())
    return name[:max_len] or "video"


def load_raw_keypoints(npz_path):
    """Load p1 output.

    Returns
        motion:     (T, 33, 3) float32, only frames where a pose was detected
        frames:     (T,) int, original video frame number of each row of motion
        visibility: (T, 33) float32
    """
    data = np.load(npz_path, allow_pickle=True)["data"]
    if len(data) == 0:
        return (np.zeros((0, N_LANDMARKS, 3), np.float32),
                np.zeros(0, int), np.zeros((0, N_LANDMARKS), np.float32))

    df = pd.DataFrame(data, columns=KEYPOINT_COLUMNS)
    motion, frames, visibility = [], [], []
    for frame, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        if len(group) != N_LANDMARKS:
            continue
        motion.append(group[["x", "y", "z"]].to_numpy(np.float32))
        visibility.append(group["visibility"].to_numpy(np.float32))
        frames.append(int(frame))

    return np.stack(motion), np.asarray(frames, int), np.stack(visibility)


def load_processed(npz_path):
    """Load p1_2 output: dict with motion (T,33,3), frames (T,), visibility (T,33)."""
    data = np.load(npz_path)
    return {key: data[key] for key in data.files}


def create_height_corrected_target(raw_seq):
    """Preprocessing used by p1_2 (from the provided baseline).

    raw_seq: (T, 33, 3). For every frame, the lower foot (landmarks 31, 32) is moved
    to y = 0 and points below the ground are clamped to 0.
    """
    seq = raw_seq.copy()
    LEFT_FOOT, RIGHT_FOOT = 31, 32

    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


MAX_FRAME_GAP = 5   # a jump of more than 5 video frames (cut scene / long detection loss) starts a new segment


def parse_time_ranges(text):
    """'0-1.5; 12-end' -> [(0.0, 1.5), (12.0, inf)] in seconds."""
    ranges = []
    for part in str(text).replace(",", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        start, _, end = part.partition("-")
        end = end.strip().lower()
        ranges.append((float(start), float("inf") if end in ("", "end") else float(end)))
    return ranges


def exclude_mask(frames, fps, ranges):
    """True for frames inside any excluded time range."""
    t = np.asarray(frames, float) / fps
    mask = np.zeros(len(t), bool)
    for start, end in ranges:
        mask |= (t >= start) & (t < end)
    return mask


def segment_ids(frames, max_gap=MAX_FRAME_GAP):
    """Contiguous segment id per row; a new segment starts where frame numbers jump."""
    frames = np.asarray(frames)
    if len(frames) == 0:
        return np.zeros(0, int)
    return np.concatenate([[0], np.cumsum(np.diff(frames) > max_gap)])


def create_windows(motion, segments=None, seq_length=SEQ_LENGTH, stride=STRIDE):
    """(T, 33, 3) -> windows (N, seq_length, 99) and the start index of each window.

    If segments (T,) is given, windows never cross a segment boundary (cut scene).
    """
    if motion.ndim != 3 or motion.shape[1:] != (N_LANDMARKS, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    if segments is None:
        segments = np.zeros(len(motion), int)
    starts = []
    for seg in np.unique(segments):
        idx = np.flatnonzero(segments == seg)
        lo, hi = idx[0], idx[-1] + 1
        starts.extend(range(lo, hi - seq_length + 1, stride))
    windows = [motion[s:s + seq_length].reshape(seq_length, -1) for s in starts]
    if not windows:
        return np.zeros((0, seq_length, N_LANDMARKS * 3), np.float32), []
    return np.asarray(windows, np.float32), starts


L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24
NORM_MODES = ("none", "body")


def normalize_windows(X, mode="none"):
    """Model-input normalisation applied per window (used by p3 and p4).

    X: (N, T, 99) -> (N, T, 99)
    none  keep coordinates as they are (baseline)
    body  per window:
          1) orientation: rotate about the vertical (y) axis so the mean hip line
             (left hip -> right hip) points along +x, i.e. every window faces the same way.
             The rotation inside the window (turns, spins, swing) is kept.
          2) position: subtract the mean mid-hip x, z of the window
          3) size: divide by the mean torso length (mid-shoulder to mid-hip)
    """
    if mode == "none":
        return X
    if mode != "body":
        raise ValueError(f"Unknown norm mode '{mode}', use one of {NORM_MODES}")

    N, T, F = X.shape
    P = X.reshape(N, T, N_LANDMARKS, 3).astype(np.float32).copy()

    hip_vec = (P[:, :, R_HIP] - P[:, :, L_HIP]).mean(axis=1)        # (N, 3)
    yaw = np.arctan2(hip_vec[:, 2], hip_vec[:, 0])                    # angle in x-z plane
    c, s = np.cos(yaw)[:, None, None], np.sin(yaw)[:, None, None]
    x, z = P[..., 0].copy(), P[..., 2].copy()
    P[..., 0] = c * x + s * z                                          # rotate by -yaw
    P[..., 2] = -s * x + c * z

    mid_hip = (P[:, :, L_HIP] + P[:, :, R_HIP]) / 2                   # (N, T, 3)
    center = mid_hip.mean(axis=1)                                      # (N, 3)
    P[..., 0] -= center[:, None, None, 0]
    P[..., 2] -= center[:, None, None, 2]

    mid_sh = (P[:, :, L_SHOULDER] + P[:, :, R_SHOULDER]) / 2
    torso = np.linalg.norm(mid_sh - mid_hip, axis=-1).mean(axis=1)    # (N,)
    P /= np.maximum(torso, 1e-6)[:, None, None, None]

    return P.reshape(N, T, F)


FEAT_MODES = ("pos", "pos_vel")
VEL_FPS = 30.0   # velocity unit: (normalised) length per second, assuming 30 fps rows (dataset_fps30)


def add_features(X, mode="pos"):
    """Extra model-input features per window (used by p3 and p4), applied after normalize_windows.

    pos      positions only (N, T, 99)
    pos_vel  positions + velocity (N, T, 198). Velocity is the frame-to-frame difference of
             every joint coordinate times VEL_FPS (per second, so its scale is close to the
             positions); the first frame of a window gets the same velocity as the second.
    """
    if mode == "pos":
        return X
    if mode != "pos_vel":
        raise ValueError(f"Unknown feature mode '{mode}', use one of {FEAT_MODES}")
    vel = np.diff(X, axis=1) * VEL_FPS
    vel = np.concatenate([vel[:, :1], vel], axis=1)
    return np.concatenate([X, vel], axis=2).astype(np.float32)


def prepare_input(X, norm="none", feat="pos"):
    """Windows (N, T, 99) -> model input: normalisation, then extra features."""
    return add_features(normalize_windows(X, norm), feat)


def class_files(base_dir, pattern):
    """{class_name: [files]} from base_dir/<class>/<pattern>, sorted."""
    base_dir = Path(base_dir)
    if not base_dir.exists():
        return {}
    loose = sorted(p.name for p in base_dir.glob(pattern) if p.is_file())
    if loose:
        print(f"[warn] {base_dir} has files outside class folders (ignored): {loose}")
    return {
        d.name: sorted(d.glob(pattern))
        for d in sorted(p for p in base_dir.iterdir() if p.is_dir())
        if any(d.glob(pattern))
    }


def resample_motion(data, fps, target_fps=30.0):
    """Resample a processed sequence to target_fps by linear interpolation in time.

    Each segment is resampled on its own, so excluded ranges / long detection gaps are
    never bridged. Returns a dict with the same keys (motion, frames, visibility, segment)
    plus 'times' (seconds); 'frames' becomes the nearest original frame number.
    """
    motion, frames, vis, seg = data["motion"], data["frames"], data["visibility"], data["segment"]
    t = frames / fps
    out = {k: [] for k in ("motion", "visibility", "segment", "times")}
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        ts = t[idx]
        new_t = np.arange(ts[0], ts[-1] + 1e-9, 1.0 / target_fps)
        flat = motion[idx].reshape(len(idx), -1)
        m = np.stack([np.interp(new_t, ts, flat[:, j]) for j in range(flat.shape[1])], axis=1)
        nearest = idx[np.clip(np.searchsorted(ts, new_t), 0, len(idx) - 1)]
        out["motion"].append(m.reshape(len(new_t), N_LANDMARKS, 3).astype(np.float32))
        out["visibility"].append(vis[nearest])
        out["segment"].append(np.full(len(new_t), s))
        out["times"].append(new_t)
    if not out["motion"]:
        return {**data, "times": t}
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["frames"] = np.round(res["times"] * fps).astype(int)
    return res


def data_dir(name):
    """data/<name>, e.g. 'processed', 'processed_fps30', 'dataset', 'dataset_fps30'."""
    return DATA_DIR / name


def load_labels(dataset=DATASET_DIR):
    with open(Path(dataset) / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [name for name, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    return labels, class_names


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def save_confusion_matrix(y_true, y_pred, class_names, path, title=""):
    """Save a confusion matrix image (rows = true, columns = predicted). Returns the matrix."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(class_names)
    cm = confusion_matrix(y_true, y_pred, n)
    row_sum = cm.sum(axis=1, keepdims=True)
    ratio = np.divide(cm, row_sum, out=np.zeros_like(cm, float), where=row_sum > 0)

    fig, ax = plt.subplots(figsize=(1.6 * n + 2, 1.4 * n + 1.5))
    ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]}\n{ratio[i, j]:.0%}", ha="center", va="center",
                    color="white" if ratio[i, j] > 0.5 else "black", fontsize=10)
    ax.set_xticks(range(n))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    acc = np.trace(cm) / max(cm.sum(), 1)
    ax.set_title(f"{title}  (acc {acc:.1%}, n={cm.sum()})".strip())
    fig.tight_layout()

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm
