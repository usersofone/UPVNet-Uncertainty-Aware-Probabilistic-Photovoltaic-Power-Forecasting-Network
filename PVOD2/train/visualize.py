
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_single_metric(
    history: Dict[str, List[float]],
    metric_name: str,
    save_path: Path,
    title: str = "",
) -> None:

    train_key = f"train_{metric_name}"
    val_key = f"val_{metric_name}"

    if train_key not in history or val_key not in history:
        print(f"[WARN] Metric {metric_name} not found in history")
        return

    epochs = range(1, len(history[train_key]) + 1)

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, history[train_key], "b-", linewidth=2, label=f"Train {metric_name.upper()}")
    plt.plot(epochs, history[val_key], "r--", linewidth=2, label=f"Val {metric_name.upper()}")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel(metric_name.upper(), fontsize=12)
    plt.title(title or f"{metric_name.upper()} Curve", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {save_path}")


def plot_training_curves(
    history: Dict[str, List[float]],
    save_dir: Path,
    run_id: str = "",
    seq_len: int = 0,
    title_prefix: str = "",
) -> List[Path]:

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []
    metric_keys = ["loss", "mae", "mse", "rmse", "r2", "mape"]

    seq_suffix = f"_seq{seq_len}" if seq_len > 0 else ""
    run_suffix = f"_{run_id}" if run_id else ""

    for metric in metric_keys:
        train_key = f"train_{metric}"
        val_key = f"val_{metric}"

        if train_key in history and val_key in history:
            filename = f"{metric}_curve{seq_suffix}{run_suffix}.png"
            save_path = save_dir / filename
            title = f"{title_prefix} {metric.upper()} Curve" if title_prefix else f"{metric.upper()} Curve"
            plot_single_metric(history, metric, save_path, title)
            saved_files.append(save_path)

    return saved_files


def plot_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    save_path: Path,
    seq_len: int = 0,
    title: str = "Predictions vs True Values",
    max_points: int = 500,
) -> None:

    preds = preds.flatten()
    targets = targets.flatten()

    if len(preds) > max_points:
        indices = np.linspace(0, len(preds) - 1, max_points, dtype=int)
        preds_plot = preds[indices]
        targets_plot = targets[indices]
        x_axis = indices
    else:
        preds_plot = preds
        targets_plot = targets
        x_axis = np.arange(len(preds))

    plt.figure(figsize=(14, 6))
    plt.plot(x_axis, targets_plot, "b-", linewidth=1.5, label="True Value", alpha=0.8)
    plt.plot(x_axis, preds_plot, "r--", linewidth=1.5, label="Predicted", alpha=0.8)
    plt.xlabel("Sample Index", fontsize=12)
    plt.ylabel("Power (standardized)", fontsize=12)

    seq_info = f" (seq_len={seq_len})" if seq_len > 0 else ""
    plt.title(f"{title}{seq_info}", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {save_path}")


def plot_scatter(
    preds: np.ndarray,
    targets: np.ndarray,
    save_path: Path,
    seq_len: int = 0,
    title: str = "Scatter Plot: Predicted vs True",
) -> None:

    preds = preds.flatten()
    targets = targets.flatten()

    plt.figure(figsize=(8, 8))
    plt.scatter(targets, preds, alpha=0.3, s=10, c="blue")

    min_val = min(targets.min(), preds.min())
    max_val = max(targets.max(), preds.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal (y=x)")

    plt.xlabel("True Value", fontsize=12)
    plt.ylabel("Predicted Value", fontsize=12)

    seq_info = f" (seq_len={seq_len})" if seq_len > 0 else ""
    plt.title(f"{title}{seq_info}", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {save_path}")


def plot_error_distribution(
    preds: np.ndarray,
    targets: np.ndarray,
    save_path: Path,
    seq_len: int = 0,
    title: str = "Prediction Error Distribution",
) -> None:

    preds = preds.flatten()
    targets = targets.flatten()
    errors = preds - targets

    plt.figure(figsize=(10, 6))
    plt.hist(errors, bins=50, edgecolor="black", alpha=0.7, color="steelblue")
    plt.axvline(x=0, color="red", linestyle="--", linewidth=2, label="Zero Error")
    plt.axvline(x=errors.mean(), color="green", linestyle="-", linewidth=2, label=f"Mean={errors.mean():.4f}")

    plt.xlabel("Prediction Error", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)

    seq_info = f" (seq_len={seq_len})" if seq_len > 0 else ""
    plt.title(f"{title}{seq_info}", fontsize=14, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved: {save_path}")
