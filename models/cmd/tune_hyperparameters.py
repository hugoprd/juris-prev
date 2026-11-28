import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline  # noqa: E402

from data.cmd.refine_data import JurisPrevPreprocessor  # noqa: E402
from logs.cmd.logger_config import setup_logger  # noqa: E402

logger = setup_logger("tune_hyperparameters", save_to_file=True)

CONFIG_PATH = ROOT_DIR / "models" / "train_config.yaml"
TARGET_COL = "target_risk"
SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "brier": "neg_brier_score",
}


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_config(cfg: dict[str, Any], config_path: Path = CONFIG_PATH) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def build_search_spaces(seed: int) -> dict[str, dict[str, Any]]:
    """
    Define regularized estimators and hyperparameter distributions for
    Logistic Regression and Random Forest to mitigate overfitting on
    tabular academic/socioeconomic data.
    """
    c_grid = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]

    return {
        "logistic_regression": {
            "base_params": {
                "max_iter": 1000,
                "random_state": seed,
            },
            "estimator": LogisticRegression(
                max_iter=1000,
                random_state=seed,
            ),
            "param_distributions": [
                {
                    "model__solver": ["lbfgs"],
                    "model__penalty": ["l2"],
                    "model__C": c_grid,
                    "model__class_weight": [None, "balanced"],
                },
                {
                    "model__solver": ["liblinear"],
                    "model__penalty": ["l1", "l2"],
                    "model__C": c_grid,
                    "model__class_weight": [None, "balanced"],
                },
            ],
        },
        "random_forest": {
            "base_params": {
                "random_state": seed,
                "n_jobs": -1,
            },
            "estimator": RandomForestClassifier(
                random_state=seed,
                n_jobs=-1,
            ),
            "param_distributions": {
                "model__n_estimators": [200, 300, 500],
                "model__max_depth": [6, 8, 10, 12, 15],
                "model__min_samples_split": [10, 20, 30, 40],
                "model__min_samples_leaf": [5, 10, 15, 25, 35],
                "model__max_features": ["sqrt", "log2", 0.5, 0.7],
                "model__bootstrap": [True],
                "model__max_samples": [0.7, 0.85, 1.0],
                "model__class_weight": [None, "balanced", "balanced_subsample"],
            },
        },
    }


def evaluate_baseline(
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    seed: int,
) -> dict[str, Any]:
    """
    Evaluate DummyClassifier under the exact same 5-fold CV split.
    """
    baseline_pipe = Pipeline(
        steps=[
            ("preprocessor", JurisPrevPreprocessor()),
            ("model", DummyClassifier(strategy="prior", random_state=seed)),
        ]
    )

    cv_res = cross_validate(
        estimator=baseline_pipe,
        X=X,
        y=y,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=-1,
    )

    summary = {
        "model": "dummy_baseline",
        "best_params": {"strategy": "prior", "random_state": seed},
        "val_roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
        "val_roc_auc_std": round(float(np.std(cv_res["test_roc_auc"])), 4),
        "train_roc_auc_mean": round(float(np.mean(cv_res["train_roc_auc"])), 4),
        "overfit_gap_auc": round(
            float(np.mean(cv_res["train_roc_auc"]) - np.mean(cv_res["test_roc_auc"])),
            4,
        ),
        "val_pr_auc_mean": round(float(np.mean(cv_res["test_pr_auc"])), 4),
        "val_brier_mean": round(float(-np.mean(cv_res["test_brier"])), 4),
    }
    logger.info(
        f"[Baseline] DummyClassifier -> Val ROC-AUC: "
        f"{summary['val_roc_auc_mean']:.4f} +/- {summary['val_roc_auc_std']:.4f} | "
        f"PR-AUC: {summary['val_pr_auc_mean']:.4f}"
    )
    return summary


def tune_model(
    model_name: str,
    estimator: Any,
    base_params: dict[str, Any],
    param_distributions: dict[str, Any] | list[dict[str, Any]],
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    n_iter: int,
    seed: int,
    max_allowed_gap: float = 0.04,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Run RandomizedSearchCV with fold-isolated preprocessing and select the best
    candidate while filtering severe train-validation overfitting gaps.
    """
    pipe = Pipeline(
        steps=[
            ("preprocessor", JurisPrevPreprocessor()),
            ("model", estimator),
        ]
    )

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=SCORING,
        refit=False,
        cv=cv,
        return_train_score=True,
        random_state=seed,
        n_jobs=-1,
        verbose=1,
    )

    logger.info(f"Starting hyperparameter search for '{model_name}' (n_iter={n_iter})...")
    search.fit(X, y)

    results_df = pd.DataFrame(search.cv_results_)
    results_df["overfit_gap_auc"] = (
        results_df["mean_train_roc_auc"] - results_df["mean_test_roc_auc"]
    )
    results_df["model_name"] = model_name
    results_df = results_df.sort_values(
        by="mean_test_roc_auc",
        ascending=False,
    ).reset_index(drop=True)

    regularized_candidates = results_df[results_df["overfit_gap_auc"] <= max_allowed_gap]
    if not regularized_candidates.empty:
        selected_row = regularized_candidates.iloc[0]
    else:
        logger.warning(
            f"[{model_name}] All candidates exceeded max_allowed_gap="
            f"{max_allowed_gap:.3f}. Falling back to lowest gap among top 5."
        )
        selected_row = (
            results_df.head(5).sort_values(by="overfit_gap_auc", ascending=True).iloc[0]
        )

    tuned_params = {
        k.replace("model__", ""): (v.item() if isinstance(v, np.generic) else v)
        for k, v in selected_row["params"].items()
    }
    full_best_params = {**base_params, **tuned_params}

    summary = {
        "model": model_name,
        "best_params": full_best_params,
        "val_roc_auc_mean": round(float(selected_row["mean_test_roc_auc"]), 4),
        "val_roc_auc_std": round(float(selected_row["std_test_roc_auc"]), 4),
        "train_roc_auc_mean": round(float(selected_row["mean_train_roc_auc"]), 4),
        "overfit_gap_auc": round(float(selected_row["overfit_gap_auc"]), 4),
        "val_pr_auc_mean": round(float(selected_row["mean_test_pr_auc"]), 4),
        "val_brier_mean": round(float(-selected_row["mean_test_brier"]), 4),
    }

    logger.info(
        f"[{model_name}] Selected -> Val ROC-AUC: {summary['val_roc_auc_mean']:.4f} "
        f"+/- {summary['val_roc_auc_std']:.4f} | Train ROC-AUC: "
        f"{summary['train_roc_auc_mean']:.4f} | Gap: {summary['overfit_gap_auc']:.4f}"
    )
    logger.info(f"[{model_name}] Best Params: {json.dumps(full_best_params)}")

    return summary, results_df


def main() -> None:
    cfg = load_config()
    seed = int(cfg.get("project", {}).get("seed", 42))
    n_splits = int(cfg.get("validation", {}).get("n_splits", 5))
    n_iter = int(cfg.get("tuning", {}).get("n_iter", 40))
    max_allowed_gap = float(cfg.get("tuning", {}).get("max_allowed_gap", 0.04))

    paths_cfg = cfg.get("paths", {})
    train_val_path = ROOT_DIR / paths_cfg.get(
        "pre_train_val", "data/processed/pre_train_val.csv"
    )
    results_dir = ROOT_DIR / paths_cfg.get("results_dir", "tests/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_val_path)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    summaries: list[dict[str, Any]] = []
    all_trials: list[pd.DataFrame] = []

    # 1. Baseline (DummyClassifier)
    baseline_summary = evaluate_baseline(X=X, y=y, cv=cv, seed=seed)
    summaries.append(baseline_summary)

    # 2. Hyperparameter Tuning (LogisticRegression & RandomForest)
    search_spaces = build_search_spaces(seed=seed)
    for model_name, spec in search_spaces.items():
        summary, trials_df = tune_model(
            model_name=model_name,
            estimator=spec["estimator"],
            base_params=spec["base_params"],
            param_distributions=spec["param_distributions"],
            X=X,
            y=y,
            cv=cv,
            n_iter=n_iter,
            seed=seed,
            max_allowed_gap=max_allowed_gap,
        )
        summaries.append(summary)
        all_trials.append(trials_df)

    # 3. Export CSV reports and update models/train_config.yaml in-place
    summary_df = pd.DataFrame(summaries).drop(columns=["best_params"])
    summary_path = results_dir / f"tuning_summary_{run_ts}.csv"
    summary_df.to_csv(summary_path, index=False)

    full_trials_df = pd.concat(all_trials, ignore_index=True)
    trials_path = results_dir / f"tuning_all_trials_{run_ts}.csv"
    full_trials_df.to_csv(trials_path, index=False)

    previous_models = cfg.get("models", {})
    updated_models: dict[str, Any] = {}
    for item in summaries:
        model_key = item["model"]
        updated_models[model_key] = {
            **previous_models.get(model_key, {}),
            "val_roc_auc_mean": item["val_roc_auc_mean"],
            "val_roc_auc_std": item["val_roc_auc_std"],
            "overfit_gap_auc": item["overfit_gap_auc"],
            "params": item["best_params"],
        }

    cfg["models"] = updated_models
    save_config(cfg, CONFIG_PATH)

    logger.info(f"Saved tuning summary to: {summary_path}")
    logger.info(f"Updated '{CONFIG_PATH}' with best model hyperparameters.")


if __name__ == "__main__":
    main()
