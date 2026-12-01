"""Shared evaluation helpers: metrics JSON, confusion matrix, training curves, sample predictions."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def save_history_plot(history, out: Path):
    h = history.history
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(h["accuracy"], label="train"); ax[0].plot(h["val_accuracy"], label="validation")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(h["loss"], label="train"); ax[1].plot(h["val_loss"], label="validation")
    ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def save_confusion_matrix(y_true, y_pred, class_names, out: Path, normalize=False):
    cm = confusion_matrix(y_true, y_pred)
    shown = cm.astype(float) / cm.sum(axis=1, keepdims=True) if normalize else cm
    fig, ax = plt.subplots(figsize=(1.1 * len(class_names) + 3, 1.0 * len(class_names) + 2.5))
    im = ax.imshow(shown, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            txt = f"{shown[i, j]:.2f}" if normalize else str(cm[i, j])
            ax.text(j, i, txt, ha="center", va="center", color="white" if shown[i, j] > shown.max() / 2 else "black", fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix" + (" (row-normalized)" if normalize else ""))
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
    return cm


def save_sample_predictions(images, y_true, y_pred, class_names, out: Path, n=12, gray=False):
    n = min(n, len(images))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(images), n, replace=False)
    cols = 6; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.4))
    for ax, i in zip(np.ravel(axes), idx):
        img = images[i]
        ax.imshow(img.squeeze(), cmap="gray" if gray else None)
        ok = y_true[i] == y_pred[i]
        ax.set_title(f"T:{class_names[y_true[i]]}\nP:{class_names[y_pred[i]]}", fontsize=8, color="green" if ok else "red")
        ax.axis("off")
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def save_metrics(y_true, y_pred, class_names, out: Path, extra=None):
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    metrics = {
        "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "n_test": int(len(y_true)),
        "per_class": {k: {m: round(float(v[m]), 4) for m in ("precision", "recall", "f1-score", "support")}
                      for k, v in report.items() if k in class_names},
    }
    if extra:
        metrics.update(extra)
    out.write_text(json.dumps(metrics, indent=2))
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0))
    return metrics
