import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import pandas as pd
import yaml

# from data.cmd.refine_data import JurisPrevPreprocessor
from logs.cmd.logger_config import setup_logger

logger = setup_logger("generate_charts", save_to_file=True)

CONFIG_PATH = ROOT_DIR / "models" / "train_config.yaml"
TARGET_COL = "target_risk"

PALETTE = {
    "dummy_baseline": "#6B7280",
    "logistic_regression": "#4E31A4",
    "random_forest": "#D97706",
    "accent_light": "#D6CFF8",
    "accent_mid": "#7C3AED",
    "positive": "#059669",
    "negative": "#DC2626",
}

MODEL_LABELS = {
    "dummy_baseline": "Dummy Baseline",
    "logistic_regression": "Logistic Regression (L1)",
    "random_forest": "Random Forest",
}


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_latest_csv(results_dir: Path, pattern: str) -> Path:
    matches = sorted(results_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No CSV file matching '{pattern}' found in {results_dir}")

    return matches[-1]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9,
        }
    )


def plot_learning_curves(
    train_dfs: dict[str, pd.DataFrame],
    charts_dir: Path,
    dpi: int,
) -> None:
    """
    Plot per-model Train vs. Validation Log-Loss and ROC-AUC trajectories
    (5-fold mean +- 1 SD) across solver iterations / ensemble tree counts.
    """
    x_labels = {
        "logistic_regression": "Solver Checkpoint (saga iterations)",
        "random_forest": "Ensemble Growth Checkpoint (x30 trees)",
    }

    for model_name, df in train_dfs.items():
        if model_name == "dummy_baseline":
            continue

        grouped = (
            df.groupby("epoch", as_index=False)
            .agg(
                train_loss_mean=("train_loss", "mean"),
                train_loss_std=("train_loss", "std"),
                val_loss_mean=("val_loss", "mean"),
                val_loss_std=("val_loss", "std"),
                train_auc_mean=("train_roc_auc", "mean"),
                train_auc_std=("train_roc_auc", "std"),
                val_auc_mean=("val_roc_auc", "mean"),
                val_auc_std=("val_roc_auc", "std"),
            )
            .fillna(0.0)
        )

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=dpi)
        color_main = PALETTE[model_name]
        epochs = grouped["epoch"].to_numpy()

        # Panel 1: Log-Loss over training progression
        ax = axes[0]
        ax.plot(
            epochs,
            grouped["train_loss_mean"],
            marker="o",
            linewidth=2.2,
            color=color_main,
            label="Train Log-Loss (Mean)",
        )
        ax.fill_between(
            epochs,
            grouped["train_loss_mean"] - grouped["train_loss_std"],
            grouped["train_loss_mean"] + grouped["train_loss_std"],
            color=color_main,
            alpha=0.14,
        )
        ax.plot(
            epochs,
            grouped["val_loss_mean"],
            marker="s",
            linestyle="--",
            linewidth=2.2,
            color="#1E293B",
            label="Validation Log-Loss (Mean)",
        )
        ax.fill_between(
            epochs,
            grouped["val_loss_mean"] - grouped["val_loss_std"],
            grouped["val_loss_mean"] + grouped["val_loss_std"],
            color="#1E293B",
            alpha=0.10,
        )
        ax.set_title(f"{MODEL_LABELS[model_name]} — Log-Loss Trajectory")
        ax.set_xlabel(x_labels.get(model_name, "Epoch"))
        ax.set_ylabel("Binary Log-Loss")
        ax.legend(loc="best")

        # Panel 2: ROC-AUC over training progression (Overfit gap check)
        ax2 = axes[1]
        ax2.plot(
            epochs,
            grouped["train_auc_mean"],
            marker="o",
            linewidth=2.2,
            color=color_main,
            label="Train ROC-AUC (Mean)",
        )
        ax2.fill_between(
            epochs,
            grouped["train_auc_mean"] - grouped["train_auc_std"],
            grouped["train_auc_mean"] + grouped["train_auc_std"],
            color=color_main,
            alpha=0.14,
        )
        ax2.plot(
            epochs,
            grouped["val_auc_mean"],
            marker="s",
            linestyle="--",
            linewidth=2.2,
            color="#1E293B",
            label="Validation ROC-AUC (Mean)",
        )
        ax2.fill_between(
            epochs,
            grouped["val_auc_mean"] - grouped["val_auc_std"],
            grouped["val_auc_mean"] + grouped["val_auc_std"],
            color="#1E293B",
            alpha=0.10,
        )
        final_gap = float(grouped["train_auc_mean"].iloc[-1] - grouped["val_auc_mean"].iloc[-1])
        ax2.set_title(f"{MODEL_LABELS[model_name]} — ROC-AUC (Final Gap: {final_gap:+.4f})")
        ax2.set_xlabel(x_labels.get(model_name, "Epoch"))
        ax2.set_ylabel("ROC-AUC")
        ax2.legend(loc="lower right")

        plt.tight_layout()
        out_path = charts_dir / f"01_learning_curve_{model_name}.png"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved chart -> {out_path}")


def main() -> None:
    cfg = load_config()
    dpi = int(cfg.get("visualization", {}).get("dpi", 300))

    paths_cfg = cfg.get("paths", {})
    models_dir = ROOT_DIR / paths_cfg.get("models_dir", "models")
    results_dir = models_dir / "results"
    charts_dir = ROOT_DIR / paths_cfg.get("charts_dir", "models/results/images")
    charts_dir.mkdir(parents=True, exist_ok=True)

    configure_style()

    train_dfs = {
        m: pd.read_csv(get_latest_csv(results_dir, f"{m}_train_metrics_*.csv"))
        for m in ["dummy_baseline", "logistic_regression", "random_forest"]
    }

    plot_learning_curves(train_dfs, charts_dir, dpi)

    logger.info(f"All charts generated successfully in {charts_dir}")


if __name__ == "__main__":
    main()
