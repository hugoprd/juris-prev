import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import yaml
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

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
        ax.set_title(f"{MODEL_LABELS[model_name]} — Trajetória Log-Loss")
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


def plot_roc_and_pr_curves_test(
    models_dir: Path,
    test_path: Path,
    charts_dir: Path,
    dpi: int,
) -> None:
    """
    Plot ROC and Precision-Recall curves on the blind test set (pre_test.csv)
    using saved .joblib artifacts and mark each model's calibrated threshold.
    """
    if not test_path.exists():
        logger.warning(f"Test dataset not found, skipping ROC/PR plot: {test_path}")
        return

    test_df = pd.read_csv(test_path)
    y_test = test_df[TARGET_COL].astype(int).to_numpy()
    prevalence = float(np.mean(y_test))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=dpi)
    ax_roc, ax_pr = axes

    plotted_any = False
    for model_name in ["dummy_baseline", "logistic_regression", "random_forest"]:
        artifact_path = models_dir / f"{model_name}.joblib"
        if not artifact_path.exists():
            logger.warning(f"Model artifact missing for ROC/PR plot: {artifact_path}")
            continue

        artifact = joblib.load(artifact_path)
        pipeline = artifact["pipeline"]
        opt_thr = float(artifact.get("optimal_threshold", 0.50))
        input_features = artifact.get(
            "input_features",
            [c for c in test_df.columns if c not in (TARGET_COL, "race1", "gender")],
        )

        y_prob = pipeline.predict_proba(test_df[input_features])[:, 1]
        roc_val = float(roc_auc_score(y_test, y_prob))
        pr_val = float(average_precision_score(y_test, y_prob))
        color = PALETTE[model_name]
        label_base = MODEL_LABELS[model_name]

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax_roc.plot(
            fpr,
            tpr,
            linewidth=2.3 if model_name != "dummy_baseline" else 1.5,
            linestyle="--" if model_name == "dummy_baseline" else "-",
            color=color,
            label=f"{label_base} (AUC = {roc_val:.4f})",
        )

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ax_pr.plot(
            rec,
            prec,
            linewidth=2.3 if model_name != "dummy_baseline" else 1.5,
            linestyle="--" if model_name == "dummy_baseline" else "-",
            color=color,
            label=f"{label_base} (PR-AUC = {pr_val:.4f})",
        )

        if model_name != "dummy_baseline":
            y_pred_opt = (y_prob >= opt_thr).astype(int)
            tp = int(np.sum((y_test == 1) & (y_pred_opt == 1)))
            fp = int(np.sum((y_test == 0) & (y_pred_opt == 1)))
            fn = int(np.sum((y_test == 1) & (y_pred_opt == 0)))
            tn = int(np.sum((y_test == 0) & (y_pred_opt == 0)))

            op_tpr = tp / max(tp + fn, 1)
            op_fpr = fp / max(fp + tn, 1)
            op_prec = tp / max(tp + fp, 1)

            ax_roc.scatter(
                [op_fpr],
                [op_tpr],
                color=color,
                edgecolor="white",
                s=75,
                zorder=5,
            )
            ax_pr.scatter(
                [op_tpr],
                [op_prec],
                color=color,
                edgecolor="white",
                s=75,
                zorder=5,
                label=f"  └ Operating Point @{opt_thr:.2f}",
            )

        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        return

    ax_roc.set_title("Test Set Cego — Curvas ROC")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.02)
    ax_roc.legend(loc="lower right")

    ax_pr.axhline(
        prevalence,
        color="#94A3B8",
        linestyle=":",
        linewidth=1.3,
        label=f"Positive Prevalence ({prevalence:.2%})",
    )
    ax_pr.set_title("Test Set Cego — Curvas Precision-Recall")
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (PPV)")
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.02)
    ax_pr.legend(loc="upper right")

    plt.tight_layout()
    out_path = charts_dir / "02_roc_pr_curves_test.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved chart -> {out_path}")


def plot_confusion_matrices(
    test_summary_df: pd.DataFrame,
    charts_dir: Path,
    dpi: int,
) -> None:
    """
    Plot side-by-side confusion matrices on the blind test set.
    """
    models = test_summary_df["model"].tolist()
    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(4.6 * len(models) + 0.8, 4.4),
        dpi=dpi,
        layout="constrained",
    )
    if len(models) == 1:
        axes = [axes]

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "juris_purple", ["#F8FAFC", "#D6CFF8", "#4E31A4"]
    )
    im = None

    for idx, (ax, (_, row)) in enumerate(zip(axes, test_summary_df.iterrows())):
        model_name = str(row["model"])
        cm = np.array(
            [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]],
            dtype=int,
        )
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, np.maximum(row_sums, 1)) * 100.0

        im = ax.imshow(cm_pct, interpolation="nearest", cmap=cmap, vmin=0, vmax=100)
        ax.grid(False)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: No Risk (0)", "Pred: Risk (1)"])
        if idx == 0:
            ax.set_yticklabels(["Actual: No Risk (0)", "Actual: Risk (1)"])
        else:
            ax.set_yticklabels([])

        for i in range(2):
            for j in range(2):
                txt_color = "white" if cm_pct[i, j] > 55 else "#0F172A"
                cell_text = f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)"
                ax.text(
                    j,
                    i,
                    cell_text,
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=10.5,
                    fontweight="bold",
                )

        thr = float(row["threshold_used"])
        f1_val = float(row["f1"])
        rec_val = float(row["recall"])
        title_str = (
            f"{MODEL_LABELS.get(model_name, model_name)}\n"
            f"Thr={thr:.2f} | F1={f1_val:.3f} | Recall={rec_val:.3f}"
        )
        ax.set_title(title_str, fontsize=10.5, fontweight="bold")

    if im is not None:
        fig.colorbar(
            im,
            ax=axes,
            shrink=0.82,
            pad=0.02,
            label="Row Percentage (%)",
        )

    out_path = charts_dir / "03_confusion_matrices_test.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved chart -> {out_path}")


def plot_metrics_and_threshold_comparison(
    test_summary_df: pd.DataFrame,
    lr_test_df: pd.DataFrame,
    rf_test_df: pd.DataFrame,
    charts_dir: Path,
    dpi: int,
) -> None:
    """
    Panel A: Compare Blind Test metrics across models.
    Panel B: Compare Default (0.50) vs. Calibrated Threshold on Test Set.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=dpi)

    # Panel A: Test metrics grouped bar chart
    ax1 = axes[0]
    metrics_cols = ["roc_auc", "pr_auc", "f1", "recall", "precision"]
    metric_labels = ["ROC-AUC", "PR-AUC", "F1-Score", "Recall", "Precision"]
    x = np.arange(len(metrics_cols))
    width = 0.26

    for idx, model_name in enumerate(
        ["dummy_baseline", "logistic_regression", "random_forest"]
    ):
        sub = test_summary_df[test_summary_df["model"] == model_name]
        if sub.empty:
            continue
        vals = [float(sub[m].iloc[0]) for m in metrics_cols]
        offset = (idx - 1) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width=width,
            color=PALETTE[model_name],
            label=MODEL_LABELS[model_name],
        )
        for bar, v in zip(bars, vals):
            if v > 0.01:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )

    ax1.set_title("Test Performance Pelos Modelos Cega (Treshold Calibrado)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels)
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.02)
    ax1.legend(loc="upper right")

    # Panel B: Threshold calibration impact (0.50 vs OOF Optimal)
    ax2 = axes[1]
    thr_metrics = ["f1", "recall", "precision", "balanced_accuracy"]
    thr_labels = ["F1-Score", "Recall", "Precision", "Balanced Acc."]
    x2 = np.arange(len(thr_metrics))
    w2 = 0.20

    configs = [
        ("LR Default (0.50)", lr_test_df, "default_0.50", "#A78BFA", "//"),
        ("LR Optimal (0.80)", lr_test_df, "optimal_oof", "#4E31A4", ""),
        ("RF Default (0.50)", rf_test_df, "default_0.50", "#FCD34D", "//"),
        ("RF Optimal (0.16)", rf_test_df, "optimal_oof", "#D97706", ""),
    ]

    for idx, (lbl, df_src, thr_type, col, hatch) in enumerate(configs):
        sub = df_src[df_src["threshold_type"] == thr_type]
        if sub.empty:
            continue
        vals = [float(sub[m].iloc[0]) for m in thr_metrics]
        offset = (idx - 1.5) * w2
        bars = ax2.bar(
            x2 + offset,
            vals,
            width=w2,
            color=col,
            hatch=hatch,
            edgecolor="#1E293B" if hatch else "none",
            linewidth=0.5,
            label=lbl,
        )
        for bar, v in zip(bars, vals):
            if v > 0.01:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                )

    ax2.set_title("Impact of Probability Threshold Calibration on Test Set")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(thr_labels)
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.02)
    ax2.legend(loc="upper right", fontsize=8.3)

    plt.tight_layout()
    out_path = charts_dir / "04_metrics_and_threshold_comparison.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved chart -> {out_path}")


def plot_statistical_tests(
    stat_df: pd.DataFrame,
    charts_dir: Path,
    dpi: int,
) -> None:
    """
    Plot paired 5-fold CV score differences with t-test & Wilcoxon p-values.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=dpi)

    pair_labels = {
        ("logistic_regression", "dummy_baseline"): "LR vs. Dummy",
        ("random_forest", "dummy_baseline"): "RF vs. Dummy",
        ("random_forest", "logistic_regression"): "RF vs. LR",
    }

    for ax, metric, title in zip(
        axes,
        ["roc_auc", "pr_auc"],
        ["Paired Fold Difference — ROC-AUC", "Paired Fold Difference — PR-AUC"],
    ):
        sub = stat_df[stat_df["metric"] == metric].copy()
        labels = [
            pair_labels.get((r["model_a"], r["model_b"]), f"{r['model_a']} - {r['model_b']}")
            for _, r in sub.iterrows()
        ]
        diffs = sub["mean_diff"].to_numpy()
        ses = np.where(
            np.abs(sub["t_statistic"]) > 1e-9,
            np.abs(diffs / sub["t_statistic"]),
            0.0,
        )
        y_pos = np.arange(len(sub))

        ax.axvline(0.0, color="#94A3B8", linestyle="--", linewidth=1.2)
        colors = [
            PALETTE["positive"] if sig else "#64748B" for sig in sub["significant_alpha_0_05"]
        ]

        for i, (d, se, c, (_, row)) in enumerate(zip(diffs, ses, colors, sub.iterrows())):
            ax.errorbar(
                d,
                i,
                xerr=1.96 * se,
                fmt="o",
                color=c,
                ecolor=c,
                elinewidth=2.0,
                capsize=4,
                markersize=8,
            )
            p_t = float(row["t_pvalue"])
            p_w = float(row["wilcoxon_pvalue"])
            ax.text(
                d,
                i + 0.16,
                f"Δ={d:+.4f} (t p={p_t:.4f} | W p={p_w:.4f})",
                ha="center",
                va="bottom",
                fontsize=8.3,
                color="#0F172A",
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_ylim(-0.5, len(sub) - 0.3)
        ax.set_xlabel("Diferença de Médias entre 5 Folds (± 95% CI)")
        ax.set_title(title)

    plt.tight_layout()
    out_path = charts_dir / "05_statistical_significance_cv.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved chart -> {out_path}")


def plot_fairness_audit(
    fairness_df: pd.DataFrame,
    charts_dir: Path,
    dpi: int,
) -> None:
    """
    Plot selection rates and group fairness gaps (SPD_Gap, TPR_Gap, FPR_Gap).
    """
    sub = fairness_df[fairness_df["model"] != "dummy_baseline"].copy()
    if sub.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=dpi, layout="constrained")

    # Panel A: Positive Alert Rates by Group
    ax1 = axes[0]
    row_labels = [
        f"{MODEL_LABELS[r['model']].split(' (')[0]}\n({r['attribute']})"
        for _, r in sub.iterrows()
    ]
    x = np.arange(len(sub))
    w = 0.35

    b1 = ax1.bar(
        x - w / 2,
        sub["pos_rate_unprivileged"],
        width=w,
        color="#4E31A4",
        label="Desprivilegiado (Black / Female)",
    )
    b2 = ax1.bar(
        x + w / 2,
        sub["pos_rate_privileged"],
        width=w,
        color="#D6CFF8",
        edgecolor="#4E31A4",
        label="Privilegiado (White / Male)",
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:.1%}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )

    ax1.set_title(
        "Risco de Índice de Alerta por Subgrupo Protegido (Teste)",
        pad=32,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(row_labels)
    ax1.set_ylabel("Índice de Previsão Positivo")
    ax1.set_ylim(0, max(sub["pos_rate_unprivileged"].max() * 1.18, 0.2))
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
    )

    # Panel B: Fairness Disparities (SPD_Gap, TPR_Gap, FPR_Gap)
    ax2 = axes[1]
    w2 = 0.26
    gap_specs = [
        ("spd_gap", "SPD Gap (Selection)", "#4E31A4"),
        ("tpr_gap", "TPR Gap (Eq. Opportunity)", "#D97706"),
        ("fpr_gap", "FPR Gap (False Alarm)", "#DC2626"),
    ]
    for idx, (col, lbl, color) in enumerate(gap_specs):
        offset = (idx - 1) * w2
        bars = ax2.bar(x + offset, sub[col], width=w2, color=color, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:+.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax2.axhline(0.0, color="#64748B", linewidth=1.0)
    ax2.set_title(
        "Espaço de Disparidade de Fairness (Desprivilegiado − Privilegiado)",
        pad=32,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(row_labels)
    ax2.set_ylabel("Espaço de Disparidade (Gap)")
    ax2.set_ylim(0, max(sub["tpr_gap"].max() * 1.18, 0.2))
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.2,
        frameon=True,
    )

    out_path = charts_dir / "06_fairness_audit_test.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved chart -> {out_path}")


def plot_feature_interpretability(
    interp_df: pd.DataFrame,
    charts_dir: Path,
    dpi: int,
) -> None:
    """
    Panel A: Logistic Regression Odds Ratios (exp(beta)) with 95% CI.
    Panel B: Random Forest Gini Feature Importances.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=dpi)

    # Panel A: Odds Ratios
    ax1 = axes[0]
    lr_df = (
        interp_df[interp_df["model"] == "logistic_regression"]
        .sort_values("odds_ratio", ascending=True)
        .reset_index(drop=True)
    )
    y_lr = np.arange(len(lr_df))
    ax1.axvline(1.0, color="#94A3B8", linestyle="--", linewidth=1.3, label="OR = 1.0 (Neutral)")

    for i, row in lr_df.iterrows():
        idx_i = int(i)  # type: ignore[arg-type]
        or_val = float(row["odds_ratio"])
        low = float(row["or_ci95_low"])
        high = float(row["or_ci95_high"])
        beta = float(row["coefficient_beta"])

        if abs(beta) < 1e-8:
            col = "#94A3B8"
        elif or_val < 1.0:
            col = PALETTE["logistic_regression"]
        else:
            col = PALETTE["negative"]

        ax1.errorbar(
            or_val,
            idx_i,
            xerr=[[or_val - low], [high - or_val]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.0,
            capsize=4,
            markersize=7,
        )
        suffix = " (L1=0)" if abs(beta) < 1e-8 else ""
        ax1.text(
            high + 0.02,
            idx_i,
            f"OR={or_val:.2f}{suffix}",
            va="center",
            ha="left",
            fontsize=8.3,
        )

    ax1.set_yticks(y_lr)
    ax1.set_yticklabels(lr_df["feature"])
    ax1.set_xlim(0.15, max(lr_df["or_ci95_high"].max() * 1.28, 1.45))
    ax1.set_xlabel("Probabilidade de Odds exp(β) com 95% de CI (Features Padronizadas)")
    ax1.set_title("Logistic Regression — Probabilidade de Odds & Seleção de Features L1")

    # Panel B: Random Forest Importances
    ax2 = axes[1]
    rf_df = (
        interp_df[interp_df["model"] == "random_forest"]
        .sort_values("importance_abs", ascending=True)
        .reset_index(drop=True)
    )
    y_rf = np.arange(len(rf_df))
    bars = ax2.barh(
        y_rf,
        rf_df["importance_abs"],
        color=PALETTE["random_forest"],
        height=0.62,
    )
    for bar, imp in zip(bars, rf_df["importance_abs"]):
        ax2.text(
            imp + 0.005,
            bar.get_y() + bar.get_height() / 2.0,
            f"{imp:.3f}",
            va="center",
            ha="left",
            fontsize=8.5,
        )

    ax2.set_yticks(y_rf)
    ax2.set_yticklabels(rf_df["feature"])
    ax2.set_xlim(0, rf_df["importance_abs"].max() * 1.18)
    ax2.set_xlabel("Redução média de Impureza (Importância de Gini)")
    ax2.set_title("Random Forest — Ranking de Importância das Features")

    plt.tight_layout()
    out_path = charts_dir / "07_feature_interpretability.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved chart -> {out_path}")


def plot_ablation_and_sensitivity(
    ablation_df: pd.DataFrame,
    charts_dir: Path,
    dpi: int,
) -> None:
    """
    Panel A: CV ROC-AUC drop when neutralizing each key feature (Ablation).
    Panel B: Test predicted risk shift under -1 SD vs +1 SD perturbation.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=dpi, layout="constrained")

    features = ablation_df["feature"].drop_duplicates().tolist()
    x = np.arange(len(features))
    w = 0.35

    # Panel A: Ablation Delta ROC-AUC
    ax1 = axes[0]
    for idx, model_name in enumerate(["logistic_regression", "random_forest"]):
        sub = ablation_df[ablation_df["model"] == model_name].set_index("feature")
        vals: list[float] = (
            sub.reindex(features)["delta_roc_auc"].to_numpy(dtype=float).tolist()
        )
        offset = (idx - 0.5) * w
        bars = ax1.bar(
            x + offset,
            vals,
            width=w,
            color=PALETTE[model_name],
            label=MODEL_LABELS[model_name],
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v - 0.0025,
                f"{v:+.3f}",
                ha="center",
                va="top",
                fontsize=8.0,
            )

    ax1.axhline(0.0, color="#64748B", linewidth=1.0)
    ax1.set_title("Feature Ablation — CV ROC-AUC Cai Quando Feature é Neutralizada")
    ax1.set_xticks(x)
    ax1.set_xticklabels(features)
    ax1.set_ylabel("Δ ROC-AUC (Ablated − Modelo Completo)")
    ax1.set_ylim(min(float(ablation_df["delta_roc_auc"].min()) * 1.22, -0.02), 0.01)
    ax1.legend(loc="lower right")

    # Panel B: Directional Sensitivity (+- 1 SD on Test Set)
    ax2 = axes[1]
    w2 = 0.20
    sens_specs = [
        ("LR (-1 SD)", "logistic_regression", "delta_prob_minus_1sd", "#4E31A4", ""),
        ("LR (+1 SD)", "logistic_regression", "delta_prob_plus_1sd", "#A78BFA", "//"),
        ("RF (-1 SD)", "random_forest", "delta_prob_minus_1sd", "#D97706", ""),
        ("RF (+1 SD)", "random_forest", "delta_prob_plus_1sd", "#FCD34D", "//"),
    ]
    for idx, (lbl, m_name, col_name, color, hatch) in enumerate(sens_specs):
        sub = ablation_df[ablation_df["model"] == m_name].set_index("feature")
        vals = sub.reindex(features)[col_name].to_numpy(dtype=float).tolist()
        offset = (idx - 1.5) * w2
        ax2.bar(
            x + offset,
            vals,
            width=w2,
            color=color,
            hatch=hatch,
            edgecolor="#1E293B" if hatch else "none",
            linewidth=0.5,
            label=lbl,
        )

    ax2.axhline(0.0, color="#64748B", linewidth=1.0)
    ax2.set_title("Análise de Sensibilidade — Média do Risco de Probabilidade de Shift (±1 SD)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(features)
    ax2.set_ylabel("Δ Média de Risco de Probabilidade Previsto")
    ax2.legend(loc="upper right", fontsize=8.3)

    out_path = charts_dir / "08_ablation_and_sensitivity.png"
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

    test_path = ROOT_DIR / paths_cfg.get("pre_test", "data/processed/pre_test.csv")
    test_summary_df = pd.read_csv(get_latest_csv(results_dir, "test_evaluation_summary_*.csv"))
    lr_test_df = pd.read_csv(
        get_latest_csv(results_dir, "logistic_regression_test_metrics_*.csv")
    )
    rf_test_df = pd.read_csv(get_latest_csv(results_dir, "random_forest_test_metrics_*.csv"))
    stat_df = pd.read_csv(get_latest_csv(results_dir, "statistical_tests_*.csv"))
    fairness_df = pd.read_csv(get_latest_csv(results_dir, "fairness_audit_test_*.csv"))
    interp_df = pd.read_csv(get_latest_csv(results_dir, "feature_interpretability_*.csv"))
    ablation_df = pd.read_csv(get_latest_csv(results_dir, "ablation_sensitivity_*.csv"))

    plot_learning_curves(train_dfs, charts_dir, dpi)
    plot_roc_and_pr_curves_test(models_dir, test_path, charts_dir, dpi)
    plot_confusion_matrices(test_summary_df, charts_dir, dpi)
    plot_metrics_and_threshold_comparison(
        test_summary_df, lr_test_df, rf_test_df, charts_dir, dpi
    )
    plot_statistical_tests(stat_df, charts_dir, dpi)
    plot_fairness_audit(fairness_df, charts_dir, dpi)
    plot_feature_interpretability(interp_df, charts_dir, dpi)
    plot_ablation_and_sensitivity(ablation_df, charts_dir, dpi)

    logger.info(f"All charts generated successfully in {charts_dir}")


if __name__ == "__main__":
    main()
