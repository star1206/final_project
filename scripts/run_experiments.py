"""Run experiments over several seeds (p3 train + p4 test for each) and summarise mean / std.

Each experiment = extra arguments for p3_train_mlp.py. Runs are named <exp>_s<seed>.
The data split (p2, seed 42) is the same for every run; the seed changes weight init and
batch order only, so the spread across seeds shows how stable a setting is.

Outputs (results/experiments/)
    runs.csv                    one row per run
    summary.csv                 mean and std per experiment
    summary.md                  same as a markdown table (for docs/experiments.md)
    <exp>_test_confusion.png    test confusion matrix summed over seeds
    <exp>_val_confusion.png     validation confusion matrix summed over seeds
    compare.png                 bar chart of the key metrics (mean +- std)

Usage
    python scripts/run_experiments.py --exps E0_baseline E1_norm_body --seeds 0 1 2
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, RESULTS_DIR, load_labels

# experiment name -> extra p3 arguments (keep every past experiment here for reproducibility)
EXPERIMENTS = {
    "E0_baseline": ["--model", "mlp", "--norm", "none"],
    "E1_norm_body": ["--model", "mlp", "--norm", "body"],
    "E2_fps30": ["--model", "mlp", "--norm", "body", "--data", "dataset_fps30"],
    "E3_vel": ["--model", "mlp", "--norm", "body", "--data", "dataset_fps30", "--feat", "pos_vel"],
    "E4_cnn1d": ["--model", "cnn1d", "--norm", "body", "--data", "dataset_fps30", "--feat", "pos_vel"],
}

SCRIPTS = Path(__file__).resolve().parent
OUT = RESULTS_DIR / "experiments"


def run(cmd):
    r = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"failed: {' '.join(cmd)}")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rate(cm, true_i, pred_i):
    cm = np.asarray(cm)
    return cm[true_i, pred_i] / max(cm[true_i].sum(), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exps", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    _, classes = load_labels()
    d, t = classes.index("dance"), classes.index("taekwondo")
    OUT.mkdir(parents=True, exist_ok=True)

    rows, cms = [], {}
    for exp in args.exps:
        for seed in args.seeds:
            name = f"{exp}_s{seed}"
            print(f"[{name}] train ...", flush=True)
            run([str(SCRIPTS / "p3_train_mlp.py"), "--exp", name, "--seed", str(seed),
                 *EXPERIMENTS[exp]])
            print(f"[{name}] test ...", flush=True)
            run([str(SCRIPTS / "p4_predict.py"), "--exp", name])

            val = load_json(RESULTS_DIR / name / "val_metrics.json")
            test = load_json(RESULTS_DIR / name / "test_metrics.json")
            row = {"exp": exp, "seed": seed, "best_epoch": val["best_epoch"],
                   "val_acc": val["val_window_acc"], "test_window_acc": test["window_acc"],
                   "test_video_acc": test["video_acc"],
                   "val_dance_to_tkd": rate(val["confusion_matrix"], d, t),
                   "test_dance_to_tkd": rate(test["confusion_windows"], d, t)}
            for i, c in enumerate(classes):
                row[f"val_{c}"] = val["per_class_acc"][c]
                row[f"test_{c}"] = test["per_class_window_acc"][c]
            rows.append(row)
            cms.setdefault(exp, {"val": 0, "test": 0})
            cms[exp]["val"] = cms[exp]["val"] + np.asarray(val["confusion_matrix"])
            cms[exp]["test"] = cms[exp]["test"] + np.asarray(test["confusion_windows"])
            print(f"   val {row['val_acc']:.3f}  test {row['test_window_acc']:.3f}  "
                  f"test dance->tkd {row['test_dance_to_tkd']:.2f}", flush=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "runs.csv", index=False)
    metrics = [c for c in runs.columns if c not in ("exp", "seed")]
    summary = runs.groupby("exp", sort=False)[metrics].agg(["mean", "std"])
    summary.to_csv(OUT / "summary.csv")

    # markdown table: mean ± std
    key = ["val_acc", "test_window_acc", "test_video_acc", "val_dance_to_tkd",
           "test_dance_to_tkd"] + [f"test_{c}" for c in classes] + ["best_epoch"]
    lines = ["| exp | " + " | ".join(key) + " |", "|---" * (len(key) + 1) + "|"]
    for exp in summary.index:
        cells = [f"{summary.loc[exp, (k, 'mean')]:.3f} ± {summary.loc[exp, (k, 'std')]:.3f}"
                 if k != "best_epoch" else
                 f"{summary.loc[exp, (k, 'mean')]:.1f} ± {summary.loc[exp, (k, 'std')]:.1f}"
                 for k in key]
        lines.append(f"| {exp} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))

    # summed confusion matrices + comparison chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import save_confusion_matrix
    for exp, m in cms.items():
        for split in ("val", "test"):
            cm = m[split]
            y_true = np.repeat(np.arange(len(classes)), cm.sum(axis=1))
            y_pred = np.concatenate([np.repeat(np.arange(len(classes)), cm[i]) for i in range(len(classes))])
            save_confusion_matrix(y_true, y_pred, classes, OUT / f"{exp}_{split}_confusion.png",
                                  f"{exp} {split} (sum of {len(args.seeds)} seeds)")

    chart = ["val_acc", "test_window_acc"] + [f"test_{c}" for c in classes] + ["test_dance_to_tkd"]
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / len(summary.index)
    for k, exp in enumerate(summary.index):
        means = [summary.loc[exp, (c, "mean")] for c in chart]
        stds = [summary.loc[exp, (c, "std")] for c in chart]
        ax.bar(np.arange(len(chart)) + k * w, means, w, yerr=stds, capsize=3, label=exp)
    ax.set_xticks(np.arange(len(chart)) + w * (len(summary.index) - 1) / 2)
    ax.set_xticklabels(chart, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"mean ± std over seeds {args.seeds}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "compare.png", dpi=150)
    print(f"\nSaved -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
