"""Figures for report sections 02-03 (experiments, failure analysis).

    python report/make_result_figures.py
-> report/assets/*.png   (failure frames need data/raw_videos)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "report"))
from common import normalize_windows  # noqa: E402
from make_figures import frame_with_pose, crop_to, imwrite, OUT  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
RES = ROOT / "results"
CLASSES = ["baseball", "dance", "taekwondo"]
COL = {"baseball": "#FF9600", "dance": "#288CEB", "taekwondo": "#A050B4"}
BLUE, DARK, GRAY = "#006CB8", "#454545", "#7A8794"
FINAL = "E1_norm_body_s1"
index = pd.read_csv(ROOT / "data" / "keypoint_index.csv")
FPS = {n: f for n, f in zip(index["name"], index["fps"])}


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def curves():
    """Validation accuracy per epoch: E0 peaks early, E1 keeps improving."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, exp, title in [(axes[0], "E0_baseline", "E0 베이스라인 (원본 좌표)"),
                           (axes[1], "E1_norm_body", "E1 몸 방향·크기 정규화")]:
        for s, ls in zip(range(3), ["-", "--", ":"]):
            h = pd.read_csv(RES / f"{exp}_s{s}" / "history.csv")
            ax.plot(h["epoch"], h["val_acc"], color=BLUE, ls=ls, lw=1.6, label=f"seed {s} 검증")
            ax.plot(h["epoch"], h["train_acc"], color=GRAY, ls=ls, lw=1.0, alpha=0.7,
                    label=f"seed {s} 학습" if s == 0 else None)
            best = h["val_acc"].idxmax()
            ax.plot(h["epoch"][best], h["val_acc"][best], "o", color=BLUE, ms=5)
        ax.set_title(title, fontsize=11, color=DARK)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("정확도")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    save(fig, "curves_E0_E1.png")


def confusion_pair():
    """Summed (3 seeds) test window confusion, E0 vs E1, row-normalised."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, exp, title in [(axes[0], "E0_baseline", "E0 베이스라인"), (axes[1], "E1_norm_body", "E1 최종 설정")]:
        M = sum(np.array(json.load(open(RES / f"{exp}_s{s}" / "test_metrics.json", encoding="utf-8"))
                         ["confusion_windows"]) for s in range(3))
        R = M / M.sum(1, keepdims=True)
        ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{R[i, j]:.0%}\n({M[i, j]})", ha="center", va="center", fontsize=9,
                        color="white" if R[i, j] > 0.55 else DARK)
        ax.set_xticks(range(3), CLASSES, fontsize=9)
        ax.set_yticks(range(3), CLASSES, fontsize=9)
        ax.set_xlabel("예측", fontsize=9)
        ax.set_ylabel("정답", fontsize=9)
        ax.set_title(title, fontsize=11, color=DARK)
    fig.tight_layout()
    save(fig, "confusion_E0_E1.png")


def final_confusion():
    m = json.load(open(RES / FINAL / "test_metrics.json", encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, key, title in [(axes[0], "confusion_windows", "윈도우 단위 (1초)"), (axes[1], "confusion_videos", "영상 단위 (확률 평균)")]:
        M = np.array(m[key])
        R = M / np.maximum(M.sum(1, keepdims=True), 1)
        ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]}", ha="center", va="center", fontsize=11,
                        color="white" if R[i, j] > 0.55 else DARK)
        ax.set_xticks(range(3), CLASSES, fontsize=9)
        ax.set_yticks(range(3), CLASSES, fontsize=9)
        ax.set_xlabel("예측", fontsize=9)
        ax.set_ylabel("정답", fontsize=9)
        ax.set_title(title, fontsize=11, color=DARK)
    fig.tight_layout()
    save(fig, "confusion_final.png")


def timelines():
    """Predicted class of every test window over time (final model)."""
    d = pd.read_csv(RES / FINAL / "test_windows.csv")
    vids = list(dict.fromkeys(d["video"]))
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for r, v in enumerate(vids):
        g = d[d["video"] == v]
        fps = FPS.get(v, 30.0)
        for _, w in g.iterrows():
            t0, t1 = w["start_frame"] / fps, w["end_frame"] / fps
            ax.barh(r, (t1 - t0) / 2 + 0.02, left=(t0 + t1) / 2 - (t1 - t0) / 4, height=0.62,
                    color=COL[w["pred_class"]], edgecolor="none")
            if not w["correct"]:
                ax.plot([(t0 + t1) / 2], [r - 0.42], marker="v", color="#D63333", ms=3.5)
        acc = g["correct"].mean()
        ax.text(-1, r, f"{g['class'].iloc[0]} · {v[-11:]}  ({acc:.0%})", ha="right", va="center", fontsize=8.5,
                color=COL[g["class"].iloc[0]])
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.set_xlabel("영상 시간 (초)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(color=COL[c], label=f"예측 {c}") for c in CLASSES]
    handles.append(Line2D([], [], marker="v", color="#D63333", ls="none", ms=5, label="틀린 윈도우"))
    ax.legend(handles=handles, ncol=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "timelines_final.png")


def nearest_neighbour_failure():
    """Most confident dance->taekwondo test window vs its nearest training window."""
    from p3_train_mlp import load_model  # noqa
    ds = ROOT / "data" / "dataset"
    meta = pd.read_csv(ds / "meta.csv")
    Xtr = normalize_windows(np.load(ds / "X_train.npy"), "body").reshape(-1, 30 * 99)
    Xte = normalize_windows(np.load(ds / "X_test.npy"), "body").reshape(-1, 30 * 99)
    mtr = meta[meta.split == "train"].reset_index(drop=True)
    mte = meta[meta.split == "test"].reset_index(drop=True)
    w = pd.read_csv(RES / FINAL / "test_windows.csv")
    wrong = w[(w["class"] == "dance") & (w["pred_class"] == "taekwondo")]
    i = wrong["p_taekwondo"].idxmax()
    dist = np.linalg.norm(Xtr - Xte[i], axis=1)
    k = int(dist.argmin())
    # share of nearest-neighbour classes for all dance->tkd windows
    nn_cls = [mtr.loc[int(np.linalg.norm(Xtr - Xte[j], axis=1).argmin()), "class"] for j in wrong.index]
    share = pd.Series(nn_cls).value_counts(normalize=True).round(2).to_dict()
    tv, tr = mte.loc[i], mtr.loc[k]
    out = {}
    for tag, row in [("test", tv), ("train", tr)]:
        vid = row["video"][-11:]
        fps = FPS.get(row["video"], 30.0)
        t = (row["start_frame"] + row["end_frame"]) / 2 / fps
        img = crop_to(frame_with_pose(vid, t), 3 / 4)
        imwrite(OUT / f"nn_{tag}.png", cv2.resize(img, (540, 720), interpolation=cv2.INTER_AREA))
        out[tag] = {"video": vid, "class": row["class"], "t": round(float(t), 1)}
    out["p_taekwondo"] = round(float(w.loc[i, "p_taekwondo"]), 2)
    out["nn_class_share_of_dance_to_tkd"] = share
    out["n_dance_to_tkd"] = int(len(wrong))
    json.dump(out, open(OUT / "nn_failure.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(out)


def mkkz_frames():
    for tag, t in [("ok", 1.5), ("bad", 4.5)]:
        img = crop_to(frame_with_pose("MkKZYsVrkno", t), 3 / 4)
        imwrite(OUT / f"mkkz_{tag}.png", cv2.resize(img, (540, 720), interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    curves()
    confusion_pair()
    final_confusion()
    timelines()
    mkkz_frames()
    nearest_neighbour_failure()
    print("done")
