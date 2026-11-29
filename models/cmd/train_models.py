import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from data.cmd.refine_data import JurisPrevPreprocessor
from logs.cmd.logger_config import setup_logger

logger = setup_logger("train_models", save_to_file=True)

CONFIG_PATH = ROOT_DIR / "models" / "train_config.yaml"
TARGET_COL = "target_risk"
EXCLUDED_SENSITIVE_COLS = ["race1", "gender"]


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_model_specs(
    models_cfg: dict[str, Any],
    seed: int,
) -> dict[str, dict[str, Any]]:
    """
    Build model estimators and parameter dictionaries from train_config.yaml.
    """
    dummy_params = {
        "strategy": "prior",
        "random_state": seed,
        **models_cfg.get("dummy_baseline", {}).get("params", {}),
    }
    lr_params = {
        "max_iter": 1000,
        "random_state": seed,
        **models_cfg.get("logistic_regression", {}).get("params", {}),
    }
    rf_params = {
        "n_estimators": 300,
        "random_state": seed,
        "n_jobs": -1,
        **models_cfg.get("random_forest", {}).get("params", {}),
    }

    return {
        "dummy_baseline": {
            "estimator": DummyClassifier(**dummy_params),
            "params": dummy_params,
        },
        "logistic_regression": {
            "estimator": LogisticRegression(**lr_params),
            "params": lr_params,
        },
        "random_forest": {
            "estimator": RandomForestClassifier(**rf_params),
            "params": rf_params,
        },
    }


def compute_stage_metrics(
    model_name: str,
    fold_idx: int,
    epoch: int,
    stage_detail: str,
    y_train: np.ndarray,
    train_prob: np.ndarray,
    y_val: np.ndarray,
    val_prob: np.ndarray,
) -> dict[str, Any]:
    """
    Compute training and validation metrics for a single training stage.
    """
    val_pred = (val_prob >= 0.50).astype(int)

    return {
        "model": model_name,
        "fold": fold_idx,
        "epoch": epoch,
        "stage_detail": stage_detail,
        "train_loss": round(float(log_loss(y_train, train_prob, labels=[0, 1])), 5),
        "val_loss": round(float(log_loss(y_val, val_prob, labels=[0, 1])), 5),
        "train_roc_auc": round(float(roc_auc_score(y_train, train_prob)), 5),
        "val_roc_auc": round(float(roc_auc_score(y_val, val_prob)), 5),
        "train_pr_auc": round(float(average_precision_score(y_train, train_prob)), 5),
        "val_pr_auc": round(float(average_precision_score(y_val, val_prob)), 5),
        "val_f1": round(float(f1_score(y_val, val_pred, zero_division=0)), 5),
        "val_recall": round(float(recall_score(y_val, val_pred, zero_division=0)), 5),
        "val_precision": round(float(precision_score(y_val, val_pred, zero_division=0)), 5),
        "val_brier": round(float(brier_score_loss(y_val, val_prob)), 5),
    }


def fit_fold_with_history(
    model_name: str,
    estimator: Any,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    fold_idx: int,
    n_stages: int = 10,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """
    Fit fold-isolated JurisPrevPreprocessor and record progressive training
    metrics ('epochs') across tree-building or solver optimization stages.
    """
    preprocessor = JurisPrevPreprocessor()
    X_tr_proc = preprocessor.fit_transform(X_train, y_train)
    X_va_proc = preprocessor.transform(X_val)

    y_tr_arr = y_train.to_numpy()
    y_va_arr = y_val.to_numpy()
    history: list[dict[str, Any]] = []

    if model_name == "random_forest":
        total_trees = int(params.get("n_estimators", 300))
        min_trees = max(10, total_trees // n_stages)
        steps = sorted({int(v) for v in np.linspace(min_trees, total_trees, n_stages)})
        rf_model = clone(estimator)
        rf_model.set_params(warm_start=True, n_estimators=steps[0])

        for epoch_idx, n_trees in enumerate(steps, start=1):
            rf_model.set_params(n_estimators=int(n_trees))
            rf_model.fit(X_tr_proc, y_tr_arr)

            tr_prob = rf_model.predict_proba(X_tr_proc)[:, 1]
            va_prob = rf_model.predict_proba(X_va_proc)[:, 1]
            history.append(
                compute_stage_metrics(
                    model_name=model_name,
                    fold_idx=fold_idx,
                    epoch=epoch_idx,
                    stage_detail=f"trees={n_trees}/{total_trees}",
                    y_train=y_tr_arr,
                    train_prob=tr_prob,
                    y_val=y_va_arr,
                    val_prob=va_prob,
                )
            )

        return history, va_prob

    if model_name == "logistic_regression":
        target_max_iter = int(params.get("max_iter", 1000))
        raw_checkpoints = [1, 2, 3, 5, 8, 12, 20, 35, 60, 100, target_max_iter]
        iter_steps = sorted({it for it in raw_checkpoints if it <= target_max_iter})

        lr_model = clone(estimator)
        lr_model.set_params(warm_start=True, max_iter=iter_steps[0])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for epoch_idx, max_it in enumerate(iter_steps, start=1):
                lr_model.set_params(max_iter=int(max_it))
                lr_model.fit(X_tr_proc, y_tr_arr)

                tr_prob = lr_model.predict_proba(X_tr_proc)[:, 1]
                va_prob = lr_model.predict_proba(X_va_proc)[:, 1]
                actual_iter = int(np.max(lr_model.n_iter_))
                history.append(
                    compute_stage_metrics(
                        model_name=model_name,
                        fold_idx=fold_idx,
                        epoch=epoch_idx,
                        stage_detail=f"solver_iter={actual_iter}/{target_max_iter}",
                        y_train=y_tr_arr,
                        train_prob=tr_prob,
                        y_val=y_va_arr,
                        val_prob=va_prob,
                    )
                )
                if actual_iter < max_it:
                    break

        clean_lr = clone(estimator)
        clean_lr.fit(X_tr_proc, y_tr_arr)
        va_prob = clean_lr.predict_proba(X_va_proc)[:, 1]

        return history, va_prob

    dummy_model = clone(estimator)
    dummy_model.fit(X_tr_proc, y_tr_arr)
    tr_prob = dummy_model.predict_proba(X_tr_proc)[:, 1]
    va_prob = dummy_model.predict_proba(X_va_proc)[:, 1]
    history.append(
        compute_stage_metrics(
            model_name=model_name,
            fold_idx=fold_idx,
            epoch=1,
            stage_detail="prior_fit=1/1",
            y_train=y_tr_arr,
            train_prob=tr_prob,
            y_val=y_va_arr,
            val_prob=va_prob,
        )
    )

    return history, va_prob


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_th: float = 0.10,
    max_th: float = 0.90,
    step: float = 0.01,
) -> tuple[float, float]:
    """
    Find probability threshold maximizing F1 on Out-of-Fold predictions.
    """
    best_threshold = 0.50
    best_f1 = -1.0

    for threshold in np.arange(min_th, max_th + step, step):
        y_pred = (y_prob >= threshold).astype(int)
        score = float(f1_score(y_true, y_pred, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_threshold = round(float(threshold), 2)

    return best_threshold, round(best_f1, 4)


def main() -> None:
    cfg = load_config()
    seed = int(cfg.get("project", {}).get("seed", 42))
    n_splits = int(cfg.get("validation", {}).get("n_splits", 5))
    n_stages = int(cfg.get("training", {}).get("n_stages", 10))

    paths_cfg = cfg.get("paths", {})
    train_val_path = ROOT_DIR / paths_cfg.get(
        "pre_train_val", "data/processed/pre_train_val.csv"
    )
    models_dir = ROOT_DIR / paths_cfg.get("models_dir", "models")
    results_dir = models_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_val_path)
    drop_cols = [TARGET_COL] + [c for c in EXCLUDED_SENSITIVE_COLS if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET_COL].astype(int)

    logger.info(
        f"Loaded {len(df)} records | Non-sensitive input features ({len(X.columns)}): "
        f"{list(X.columns)}"
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    model_specs = get_model_specs(models_cfg=cfg.get("models", {}), seed=seed)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    summaries: list[dict[str, Any]] = []

    for model_name, spec in model_specs.items():
        logger.info(f"Training '{model_name}' with {n_splits}-Fold Stratified CV...")
        oof_probs = np.zeros(len(X), dtype=float)
        all_stage_rows: list[dict[str, Any]] = []
        fold_final_rows: list[dict[str, Any]] = []

        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

            fold_history, val_probs = fit_fold_with_history(
                model_name=model_name,
                estimator=spec["estimator"],
                params=spec["params"],
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                fold_idx=fold_idx,
                n_stages=n_stages,
            )
            oof_probs[val_idx] = val_probs
            all_stage_rows.extend(fold_history)
            fold_final_rows.append(fold_history[-1])

        # Export per-epoch/stage training metrics CSV in models/results/
        stage_df = pd.DataFrame(all_stage_rows)
        metrics_csv_path = results_dir / f"{model_name}_train_metrics_{run_ts}.csv"
        stage_df.to_csv(metrics_csv_path, index=False)

        # Calibrate optimal decision threshold on Out-of-Fold predictions
        y_arr = y.to_numpy()
        if model_name == "dummy_baseline":
            best_threshold = 0.50
        else:
            best_threshold, _ = find_optimal_threshold(y_true=y_arr, y_prob=oof_probs)

        oof_preds = (oof_probs >= best_threshold).astype(int)

        # Fit final full pipeline on 100% of non-sensitive pre_train_val
        final_pipeline = Pipeline(
            steps=[
                ("preprocessor", JurisPrevPreprocessor()),
                ("model", clone(spec["estimator"])),
            ]
        )
        final_pipeline.fit(X, y)

        model_artifact_path = models_dir / f"{model_name}.joblib"
        joblib.dump(
            {
                "model_name": model_name,
                "pipeline": final_pipeline,
                "optimal_threshold": best_threshold,
                "input_features": list(X.columns),
                "params": spec["params"],
                "trained_at": run_ts,
            },
            model_artifact_path,
        )

        final_fold_df = pd.DataFrame(fold_final_rows)
        summary = {
            "model": model_name,
            "cv_roc_auc_mean": round(float(final_fold_df["val_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(final_fold_df["val_roc_auc"].std(ddof=1)), 4),
            "cv_pr_auc_mean": round(float(final_fold_df["val_pr_auc"].mean()), 4),
            "cv_val_loss_mean": round(float(final_fold_df["val_loss"].mean()), 4),
            "cv_brier_mean": round(float(final_fold_df["val_brier"].mean()), 4),
            "optimal_threshold": best_threshold,
            "oof_f1": round(float(f1_score(y_arr, oof_preds, zero_division=0)), 4),
            "oof_recall": round(float(recall_score(y_arr, oof_preds, zero_division=0)), 4),
            "oof_precision": round(
                float(precision_score(y_arr, oof_preds, zero_division=0)), 4
            ),
            "metrics_csv": str(metrics_csv_path.relative_to(ROOT_DIR)),
            "model_artifact": str(model_artifact_path.relative_to(ROOT_DIR)),
        }
        summaries.append(summary)

        logger.info(
            f"[{model_name}] CV ROC-AUC: {summary['cv_roc_auc_mean']:.4f} +/- "
            f"{summary['cv_roc_auc_std']:.4f} | Val Loss: "
            f"{summary['cv_val_loss_mean']:.4f} | Threshold*: {best_threshold:.2f} "
            f"| OOF F1: {summary['oof_f1']:.4f}"
        )
        logger.info(f"[{model_name}] Metrics saved -> {metrics_csv_path}")
        logger.info(f"[{model_name}] Model saved   -> {model_artifact_path}")

    summary_df = pd.DataFrame(summaries)
    summary_csv_path = results_dir / f"cv_training_summary_{run_ts}.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    logger.info(f"Consolidated CV summary saved -> {summary_csv_path}")


if __name__ == "__main__":
    main()
