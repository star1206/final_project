"""p3: train a classifier on data/dataset and save the model + training results.

The number of classes and the input size are read from the data (labels.json, X_train
shape), so the baseline's hard-coded num_classes=2 no longer applies.

Outputs (per experiment name --exp)
    checkpoints/<exp>.pth           best epoch by validation accuracy (+ model config)
    results/<exp>/config.json       hyper-parameters
    results/<exp>/history.csv       loss / accuracy per epoch
    results/<exp>/curves.png        learning curves
    results/<exp>/val_confusion_matrix.png
    results/<exp>/val_metrics.json  window / per-class / per-video validation accuracy

Usage
    python scripts/p3_train_mlp.py                          # baseline MLP, exp name "baseline_mlp"
    python scripts/p3_train_mlp.py --exp my_exp --epochs 50 --lr 0.0005
    python scripts/p3_train_mlp.py --exp norm_body_mlp --norm body   # body orientation/size norm
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from common import (ROOT, data_dir, CHECKPOINT_DIR, RESULTS_DIR, load_labels,
                    save_confusion_matrix, prepare_input, NORM_MODES, FEAT_MODES)


class ActionMLP(nn.Module):
    """Provided baseline: flatten (30, 99) -> 128 -> 64 -> num_classes."""

    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionCNN1D(nn.Module):
    """Temporal 1D CNN (experiment E4): (N, T, F) -> conv over time -> mean over time -> classes.

    Two Conv1d layers (kernel 5 = 1/6 s at 30 fps) look for short motion patterns with the same
    weights at every time step; averaging over time makes the result independent of *when* in
    the window the pattern happens. No batch norm / dropout, so the only change from the MLP is
    the architecture.
    """

    def __init__(self, n_features=99, num_classes=3, channels=64, kernel=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel, padding=kernel // 2),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x):                       # x: (N, T, F)
        h = self.features(x.transpose(1, 2))    # (N, C, T)
        return self.classifier(h.mean(dim=2))


# Add new models here; each takes (seq_len, n_features, num_classes).
MODELS = {
    "mlp": lambda seq_len, n_features, num_classes: ActionMLP(seq_len * n_features, num_classes),
    "cnn1d": lambda seq_len, n_features, num_classes: ActionCNN1D(n_features, num_classes),
}


def build_model(name, seq_len, n_features, num_classes):
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODELS)}")
    return MODELS[name](seq_len, n_features, num_classes)


def load_model(exp, device="cpu"):
    """Rebuild a trained model from checkpoints/<exp>.pth. Returns (model, checkpoint dict)."""
    ckpt = torch.load(CHECKPOINT_DIR / f"{exp}.pth", map_location=device, weights_only=False)
    model = build_model(ckpt["model"], ckpt["seq_len"], ckpt["n_features"], len(ckpt["labels"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict_proba(model, X, device="cpu", batch_size=256):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def save_curves(history, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ("loss", "acc")):
        ax.plot(history["epoch"], history[f"train_{key}"], label="train")
        ax.plot(history["epoch"], history[f"val_{key}"], label="val")
        ax.set_xlabel("epoch")
        ax.set_title(key)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="baseline_mlp", help="experiment name (output folder)")
    parser.add_argument("--model", default="mlp", choices=list(MODELS))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", default="dataset", help="dataset folder under data/ (p2 output)")
    parser.add_argument("--norm", default="none", choices=NORM_MODES,
                        help="input normalisation per window (see common.normalize_windows)")
    parser.add_argument("--feat", default="pos", choices=FEAT_MODES,
                        help="input features (see common.add_features)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    DATASET_DIR = data_dir(args.data)
    labels, class_names = load_labels(DATASET_DIR)
    X_train = np.load(DATASET_DIR / "X_train.npy")
    y_train = np.load(DATASET_DIR / "y_train.npy")
    X_val = np.load(DATASET_DIR / "X_val.npy")
    X_train = prepare_input(X_train, args.norm, args.feat)
    X_val = prepare_input(X_val, args.norm, args.feat)
    y_val = np.load(DATASET_DIR / "y_val.npy")
    _, seq_len, n_features = X_train.shape
    print(f"Classes: {class_names}")
    print(f"X_train {X_train.shape}  X_val {X_val.shape}")

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
        batch_size=args.batch_size)

    model = build_model(args.model, seq_len, n_features, len(labels)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(model)
    print(f"Parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    out_dir = RESULTS_DIR / args.exp
    out_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / f"{args.exp}.pth"

    history = []
    best_val_acc, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f"Epoch {epoch:02d}/{args.epochs} | Train Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.3f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save({
                "state_dict": model.state_dict(),
                "model": args.model, "seq_len": seq_len, "n_features": n_features,
                "labels": labels, "args": vars(args), "epoch": epoch, "val_acc": val_acc,
                "norm": args.norm, "feat": args.feat, "data": args.data,
            }, ckpt_path)

    history = pd.DataFrame(history)
    history.to_csv(out_dir / "history.csv", index=False)
    save_curves(history, out_dir / "curves.png", f"{args.exp} (best epoch {best_epoch})")

    # ---- validation analysis with the best checkpoint ----
    model, _ = load_model(args.exp, device)
    probs = predict_proba(model, X_val, device)
    pred = probs.argmax(axis=1)
    cm = save_confusion_matrix(y_val, pred, class_names, out_dir / "val_confusion_matrix.png",
                               f"{args.exp} - validation windows")

    meta = pd.read_csv(DATASET_DIR / "meta.csv")
    meta_val = meta[meta["split"] == "val"].reset_index(drop=True)
    per_video = {}
    if len(meta_val) == len(pred):
        meta_val["pred"] = pred
        for video, g in meta_val.groupby("video"):
            per_video[video] = {"class": g["class"].iloc[0],
                                "window_acc": round(float((g["pred"] == g["label"]).mean()), 3),
                                "windows": len(g)}

    metrics = {
        "exp": args.exp, "best_epoch": best_epoch, "val_window_acc": round(float(best_val_acc), 4),
        "per_class_acc": {c: round(float(cm[i, i] / max(cm[i].sum(), 1)), 4)
                          for i, c in enumerate(class_names)},
        "confusion_matrix": cm.tolist(), "per_video": per_video, "parameters": n_params,
    }
    with open(out_dir / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "seq_len": seq_len, "n_features": n_features,
                   "classes": class_names, "train_windows": len(y_train),
                   "val_windows": len(y_val)}, f, indent=2, ensure_ascii=False)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f} (epoch {best_epoch})")
    print(f"Model   -> {ckpt_path.relative_to(ROOT)}")
    print(f"Results -> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
