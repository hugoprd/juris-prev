import sys
from datetime import datetime
from pathlib import Path
from typing import Any, cast

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import yaml
import math
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

# from data.cmd.refine_data import JurisPrevPreprocessor  # noqa: E401
from logs.cmd.logger_config import setup_logger

logger = setup_logger("evaluate_test", save_to_file=True)

CONFIG_PATH = ROOT_DIR / "models" / "train_config.yaml"
TARGET_COL = "target_risk"
EXCLUDED_SENSITIVE_COLS = ["race1", "gender"]
MODEL_NAMES = ["dummy_baseline", "logistic_regression", "random_forest"]


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute full binary classification metrics and confusion matrix counts."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "threshold_used": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "log_loss": round(float(log_loss(y_true, y_prob, labels=[0, 1])), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "specificity": round(specificity, 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_group_fairness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_series: pd.Series,
    unprivileged_val: str,
    privileged_val: str,
    attribute_name: str,
) -> dict[str, Any]:
    """
    Compute Statistical Parity Difference (SPD_Gap), Disparate Impact (DI),
    True Positive Rate Gap (TPR_Gap), False Positive Rate Gap (FPR_Gap),
    and Equalized Odds Difference between two demographic groups.
    """
    groups = group_series.astype(str).str.strip().str.lower().to_numpy()
    unpriv_mask = groups == unprivileged_val.lower()
    priv_mask = groups == privileged_val.lower()

    sel_unpriv = float(np.mean(y_pred[unpriv_mask])) if np.any(unpriv_mask) else 0.0
    sel_priv = float(np.mean(y_pred[priv_mask])) if np.any(priv_mask) else 0.0
    spd_gap = sel_unpriv - sel_priv
    disp_impact = (sel_unpriv / sel_priv) if sel_priv > 0 else np.nan

    unpriv_pos = unpriv_mask & (y_true == 1)
    priv_pos = priv_mask & (y_true == 1)
    tpr_unpriv = float(np.mean(y_pred[unpriv_pos])) if np.any(unpriv_pos) else 0.0
    tpr_priv = float(np.mean(y_pred[priv_pos])) if np.any(priv_pos) else 0.0
    tpr_gap = tpr_unpriv - tpr_priv

    unpriv_neg = unpriv_mask & (y_true == 0)
    priv_neg = priv_mask & (y_true == 0)
    fpr_unpriv = float(np.mean(y_pred[unpriv_neg])) if np.any(unpriv_neg) else 0.0
    fpr_priv = float(np.mean(y_pred[priv_neg])) if np.any(priv_neg) else 0.0
    fpr_gap = fpr_unpriv - fpr_priv

    eq_odds_diff = max(abs(tpr_gap), abs(fpr_gap))

    return {
        "attribute": attribute_name,
        "unprivileged_group": unprivileged_val,
        "privileged_group": privileged_val,
        "n_unprivileged": int(np.sum(unpriv_mask)),
        "n_privileged": int(np.sum(priv_mask)),
        "pos_rate_unprivileged": round(sel_unpriv, 5),
        "pos_rate_privileged": round(sel_priv, 5),
        "spd_gap": round(spd_gap, 5),
        "disparate_impact": (
            round(float(disp_impact), 5) if not np.isnan(disp_impact) else np.nan
        ),
        "tpr_unprivileged": round(tpr_unpriv, 5),
        "tpr_privileged": round(tpr_priv, 5),
        "tpr_gap": round(tpr_gap, 5),
        "fpr_unprivileged": round(fpr_unpriv, 5),
        "fpr_privileged": round(fpr_priv, 5),
        "fpr_gap": round(fpr_gap, 5),
        "equalized_odds_diff": round(eq_odds_diff, 5),
    }


def run_cv_statistical_tests(
    artifacts: dict[str, dict[str, Any]],
    X_train_val: pd.DataFrame,
    y_train_val: pd.Series,
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """
    Evaluate all models on the exact same 5-Fold CV splits and run paired
    Student's t-test and Wilcoxon signed-rank test on fold ROC-AUC and PR-AUC.
    """
    fold_scores: dict[str, dict[str, list[float]]] = {
        name: {"roc_auc": [], "pr_auc": []} for name in artifacts
    }

    for train_idx, val_idx in cv.split(X_train_val, y_train_val):
        X_tr, y_tr = X_train_val.iloc[train_idx], y_train_val.iloc[train_idx]
        X_va, y_va = X_train_val.iloc[val_idx], y_train_val.iloc[val_idx]

        for name, art in artifacts.items():
            pipe = clone(art["pipeline"])
            pipe.fit(X_tr, y_tr)
            probs = pipe.predict_proba(X_va)[:, 1]
            fold_scores[name]["roc_auc"].append(float(roc_auc_score(y_va, probs)))
            fold_scores[name]["pr_auc"].append(float(average_precision_score(y_va, probs)))

    pairs = [
        ("logistic_regression", "dummy_baseline"),
        ("random_forest", "dummy_baseline"),
        ("random_forest", "logistic_regression"),
    ]
    rows: list[dict[str, Any]] = []

    for model_a, model_b in pairs:
        if model_a not in fold_scores or model_b not in fold_scores:
            continue
        for metric in ["roc_auc", "pr_auc"]:
            scores_a = np.array(fold_scores[model_a][metric])
            scores_b = np.array(fold_scores[model_b][metric])
            diff = scores_a - scores_b

            t_stat, t_pval = stats.ttest_rel(scores_a, scores_b)
            if np.allclose(diff, 0.0):
                w_stat = float("nan")
                w_pval = float("nan")
            else:
                raw_stat, raw_pval = cast(tuple[Any, Any], stats.wilcoxon(diff))
                w_stat = float(np.asarray(raw_stat).item())
                w_pval = float(np.asarray(raw_pval).item())

            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "mean_a": round(float(np.mean(scores_a)), 5),
                    "std_a": round(float(np.std(scores_a, ddof=1)), 5),
                    "mean_b": round(float(np.mean(scores_b)), 5),
                    "std_b": round(float(np.std(scores_b, ddof=1)), 5),
                    "mean_diff": round(float(np.mean(diff)), 5),
                    "t_statistic": round(float(t_stat), 5),
                    "t_pvalue": round(float(t_pval), 6),
                    "wilcoxon_stat": (round(w_stat, 5) if not math.isnan(w_stat) else np.nan),
                    "wilcoxon_pvalue": (round(w_pval, 6) if not math.isnan(w_pval) else np.nan),
                    "significant_alpha_0_05": bool(t_pval < 0.05),
                }
            )

    return pd.DataFrame(rows)


def extract_interpretability(
    artifacts: dict[str, dict[str, Any]],
    X_train_val: pd.DataFrame,
    y_train_val: pd.Series,
) -> pd.DataFrame:
    """
    Extract standardized coefficients, Odds Ratios (exp(beta)), and Wald p-values
    for Logistic Regression, plus Gini feature importances for Random Forest.
    """
    rows: list[dict[str, Any]] = []

    if "logistic_regression" in artifacts:
        lr_pipe: Pipeline = artifacts["logistic_regression"]["pipeline"]
        preproc = lr_pipe.named_steps["preprocessor"]
        lr_model = lr_pipe.named_steps["model"]

        X_proc = preproc.transform(X_train_val)
        feature_names = (
            list(X_proc.columns)
            if hasattr(X_proc, "columns")
            else [f"f_{i}" for i in range(X_proc.shape[1])]
        )
        X_mat = np.asarray(X_proc, dtype=float)
        X_design = np.column_stack([np.ones(len(X_mat)), X_mat])

        probs = lr_model.predict_proba(X_proc)[:, 1]
        weights = probs * (1.0 - probs)
        c_val = float(getattr(lr_model, "C", 1.0))
        reg_diag = np.diag([0.0] + [1.0 / c_val] * X_mat.shape[1])

        fisher_info = (X_design.T * weights) @ X_design + reg_diag
        cov_matrix = np.linalg.pinv(fisher_info)
        std_errors = np.sqrt(np.maximum(np.diag(cov_matrix)[1:], 1e-12))

        coefs = lr_model.coef_.ravel()
        z_scores = coefs / std_errors
        p_values = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_scores)))
        odds_ratios = np.exp(coefs)
        ci_low = np.exp(coefs - 1.96 * std_errors)
        ci_high = np.exp(coefs + 1.96 * std_errors)

        for feat, beta, se, z_val, p_val, or_val, low, high in zip(
            feature_names,
            coefs,
            std_errors,
            z_scores,
            p_values,
            odds_ratios,
            ci_low,
            ci_high,
        ):
            rows.append(
                {
                    "model": "logistic_regression",
                    "feature": feat,
                    "coefficient_beta": round(float(beta), 5),
                    "std_error": round(float(se), 5),
                    "z_statistic": round(float(z_val), 5),
                    "p_value": round(float(p_val), 6),
                    "odds_ratio": round(float(or_val), 5),
                    "or_ci95_low": round(float(low), 5),
                    "or_ci95_high": round(float(high), 5),
                    "importance_abs": round(float(abs(beta)), 5),
                }
            )

    if "random_forest" in artifacts:
        rf_pipe: Pipeline = artifacts["random_forest"]["pipeline"]
        preproc = rf_pipe.named_steps["preprocessor"]
        rf_model = rf_pipe.named_steps["model"]

        X_proc = preproc.transform(X_train_val)
        feature_names = (
            list(X_proc.columns)
            if hasattr(X_proc, "columns")
            else [f"f_{i}" for i in range(X_proc.shape[1])]
        )
        importances = rf_model.feature_importances_
        for feat, imp in zip(feature_names, importances):
            rows.append(
                {
                    "model": "random_forest",
                    "feature": feat,
                    "coefficient_beta": np.nan,
                    "std_error": np.nan,
                    "z_statistic": np.nan,
                    "p_value": np.nan,
                    "odds_ratio": np.nan,
                    "or_ci95_low": np.nan,
                    "or_ci95_high": np.nan,
                    "importance_abs": round(float(imp), 5),
                }
            )

    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        df_out = df_out.sort_values(
            by=["model", "importance_abs"],
            ascending=[True, False],
        ).reset_index(drop=True)
    return df_out


def run_ablation_and_sensitivity(
    artifacts: dict[str, dict[str, Any]],
    X_train_val: pd.DataFrame,
    y_train_val: pd.Series,
    X_test: pd.DataFrame,
    cv: StratifiedKFold,
    top_features: list[str],
) -> pd.DataFrame:
    """
    1. Feature Ablation (5-Fold CV on pre_train_val): neutralize each key raw
       feature using its training-fold median/mode so JurisPrevPreprocessor keeps
       its expected schema while removing all variance from that feature.
    2. Directional Sensitivity (on X_test): measure mean predicted risk shift
       when perturbing each key feature by -1 SD and +1 SD.
    """
    rows: list[dict[str, Any]] = []
    eval_models = [m for m in ["logistic_regression", "random_forest"] if m in artifacts]

    for model_name in eval_models:
        base_pipe: Pipeline = artifacts[model_name]["pipeline"]
        base_probs_test = base_pipe.predict_proba(X_test)[:, 1]
        base_mean_prob = float(np.mean(base_probs_test))

        # Baseline CV reference
        base_cv_aucs: list[float] = []
        base_cv_prs: list[float] = []
        for tr_idx, va_idx in cv.split(X_train_val, y_train_val):
            p_clone = clone(base_pipe)
            p_clone.fit(X_train_val.iloc[tr_idx], y_train_val.iloc[tr_idx])
            va_p = p_clone.predict_proba(X_train_val.iloc[va_idx])[:, 1]
            base_cv_aucs.append(float(roc_auc_score(y_train_val.iloc[va_idx], va_p)))
            base_cv_prs.append(float(average_precision_score(y_train_val.iloc[va_idx], va_p)))

        base_auc_mean = float(np.mean(base_cv_aucs))
        base_pr_mean = float(np.mean(base_cv_prs))

        for feat in top_features:
            if feat not in X_train_val.columns:
                continue

            # A. Ablation via 5-Fold CV (zero schema break & zero test leakage)
            abl_aucs: list[float] = []
            abl_prs: list[float] = []
            is_num = pd.api.types.is_numeric_dtype(X_train_val[feat])

            for tr_idx, va_idx in cv.split(X_train_val, y_train_val):
                X_tr_abl = X_train_val.iloc[tr_idx].copy()
                X_va_abl = X_train_val.iloc[va_idx].copy()

                fill_val = (
                    float(X_tr_abl[feat].median()) if is_num else X_tr_abl[feat].mode().iloc[0]
                )
                X_tr_abl[feat] = fill_val
                X_va_abl[feat] = fill_val

                abl_pipe = clone(base_pipe)
                abl_pipe.fit(X_tr_abl, y_train_val.iloc[tr_idx])
                va_p = abl_pipe.predict_proba(X_va_abl)[:, 1]
                abl_aucs.append(float(roc_auc_score(y_train_val.iloc[va_idx], va_p)))
                abl_prs.append(float(average_precision_score(y_train_val.iloc[va_idx], va_p)))

            # B. Sensitivity (+/- 1 SD perturbation on X_test)
            feat_std = float(X_train_val[feat].std(ddof=0))
            X_minus = X_test.copy()
            X_plus = X_test.copy()
            X_minus[feat] = X_minus[feat] - feat_std
            X_plus[feat] = X_plus[feat] + feat_std

            prob_minus = float(np.mean(base_pipe.predict_proba(X_minus)[:, 1]))
            prob_plus = float(np.mean(base_pipe.predict_proba(X_plus)[:, 1]))

            rows.append(
                {
                    "model": model_name,
                    "feature": feat,
                    "cv_base_roc_auc": round(base_auc_mean, 5),
                    "cv_ablated_roc_auc": round(float(np.mean(abl_aucs)), 5),
                    "delta_roc_auc": round(float(np.mean(abl_aucs)) - base_auc_mean, 5),
                    "cv_base_pr_auc": round(base_pr_mean, 5),
                    "cv_ablated_pr_auc": round(float(np.mean(abl_prs)), 5),
                    "delta_pr_auc": round(float(np.mean(abl_prs)) - base_pr_mean, 5),
                    "test_base_mean_prob": round(base_mean_prob, 5),
                    "test_prob_minus_1sd": round(prob_minus, 5),
                    "delta_prob_minus_1sd": round(prob_minus - base_mean_prob, 5),
                    "test_prob_plus_1sd": round(prob_plus, 5),
                    "delta_prob_plus_1sd": round(prob_plus - base_mean_prob, 5),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    seed = int(cfg.get("project", {}).get("seed", 42))
    n_splits = int(cfg.get("validation", {}).get("n_splits", 5))

    paths_cfg = cfg.get("paths", {})
    train_val_path = ROOT_DIR / paths_cfg.get(
        "pre_train_val", "data/processed/pre_train_val.csv"
    )
    test_path = ROOT_DIR / paths_cfg.get("pre_test", "data/processed/pre_test.csv")
    sensitive_test_path = ROOT_DIR / paths_cfg.get(
        "sensitive_test", "data/refined/sensitive_test.csv"
    )
    models_dir = ROOT_DIR / paths_cfg.get("models_dir", "models")
    results_dir = models_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(test_path)
    sensitive_test_df = pd.read_csv(sensitive_test_path)
    y_test = test_df[TARGET_COL].astype(int).to_numpy()

    train_val_df = pd.read_csv(train_val_path)
    drop_cols = [TARGET_COL] + [c for c in EXCLUDED_SENSITIVE_COLS if c in train_val_df.columns]
    X_train_val = train_val_df.drop(columns=drop_cols)
    y_train_val = train_val_df[TARGET_COL].astype(int)

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    artifacts: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    fairness_rows: list[dict[str, Any]] = []

    # 1. Single Blind Evaluation on pre_test.csv (without sensitive inputs)
    for model_name in MODEL_NAMES:
        artifact_path = models_dir / f"{model_name}.joblib"
        if not artifact_path.exists():
            logger.warning(f"Artifact not found, skipping: {artifact_path}")
            continue

        artifact = joblib.load(artifact_path)
        artifacts[model_name] = artifact

        pipeline: Pipeline = artifact["pipeline"]
        opt_threshold = float(artifact.get("optimal_threshold", 0.50))
        input_features: list[str] = artifact.get("input_features", list(X_train_val.columns))

        # Ensure strictly non-sensitive features enter the model
        X_test = test_df[input_features]
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred_opt = (y_prob >= opt_threshold).astype(int)

        metrics_opt = compute_classification_metrics(
            y_true=y_test,
            y_prob=y_prob,
            threshold=opt_threshold,
        )
        metrics_default = compute_classification_metrics(
            y_true=y_test,
            y_prob=y_prob,
            threshold=0.50,
        )

        # External fairness audit on test predictions using sensitive_test.csv
        race_fairness = compute_group_fairness(
            y_true=y_test,
            y_pred=y_pred_opt,
            group_series=sensitive_test_df["race1"],
            unprivileged_val="black",
            privileged_val="white",
            attribute_name="race1",
        )
        gender_fairness = compute_group_fairness(
            y_true=y_test,
            y_pred=y_pred_opt,
            group_series=sensitive_test_df["gender"],
            unprivileged_val="female",
            privileged_val="male",
            attribute_name="gender",
        )
        for f_row in (race_fairness, gender_fairness):
            fairness_rows.append({"model": model_name, **f_row})

        # Per-model test metrics CSV in models/results/ (mirrors train_models.py)
        model_test_rows = [
            {
                "model": model_name,
                "split": "test",
                "threshold_type": "optimal_oof",
                **metrics_opt,
                "race_spd_gap_bw": race_fairness["spd_gap"],
                "race_tpr_gap_bw": race_fairness["tpr_gap"],
                "race_disparate_impact_bw": race_fairness["disparate_impact"],
                "race_equalized_odds_bw": race_fairness["equalized_odds_diff"],
                "gender_spd_gap_fm": gender_fairness["spd_gap"],
                "gender_tpr_gap_fm": gender_fairness["tpr_gap"],
            },
            {
                "model": model_name,
                "split": "test",
                "threshold_type": "default_0.50",
                **metrics_default,
                "race_spd_gap_bw": np.nan,
                "race_tpr_gap_bw": np.nan,
                "race_disparate_impact_bw": np.nan,
                "race_equalized_odds_bw": np.nan,
                "gender_spd_gap_fm": np.nan,
                "gender_tpr_gap_fm": np.nan,
            },
        ]
        model_csv_path = results_dir / f"{model_name}_test_metrics_{run_ts}.csv"
        pd.DataFrame(model_test_rows).to_csv(model_csv_path, index=False)

        summary_rows.append(model_test_rows[0])

        logger.info(
            f"[{model_name}] Test ROC-AUC: {metrics_opt['roc_auc']:.4f} | "
            f"PR-AUC: {metrics_opt['pr_auc']:.4f} | F1 (@{opt_threshold:.2f}): "
            f"{metrics_opt['f1']:.4f} | Recall: {metrics_opt['recall']:.4f} | "
            f"Precision: {metrics_opt['precision']:.4f}"
        )
        logger.info(
            f"[{model_name}] Fairness (Black vs White) -> SPD_Gap: "
            f"{race_fairness['spd_gap']:.4f} | TPR_Gap: "
            f"{race_fairness['tpr_gap']:.4f} | DI: "
            f"{race_fairness['disparate_impact']:.4f}"
        )
        logger.info(f"[{model_name}] Test metrics saved -> {model_csv_path}")

    # Save consolidated test evaluation & fairness CSVs
    summary_csv_path = results_dir / f"test_evaluation_summary_{run_ts}.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv_path, index=False)

    fairness_csv_path = results_dir / f"fairness_audit_test_{run_ts}.csv"
    pd.DataFrame(fairness_rows).to_csv(fairness_csv_path, index=False)

    # 2. Paired Hypothesis Tests across 5-Fold CV [Section 2(d)]
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    stat_tests_df = run_cv_statistical_tests(
        artifacts=artifacts,
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        cv=cv,
    )
    stat_csv_path = results_dir / f"statistical_tests_{run_ts}.csv"
    stat_tests_df.to_csv(stat_csv_path, index=False)
    logger.info(f"Saved paired CV statistical tests -> {stat_csv_path}")

    # 3. Feature Interpretability (Coefficients, Odds Ratios, p-values) [Section 3(a-b)]
    interp_df = extract_interpretability(
        artifacts=artifacts,
        X_train_val=X_train_val,
        y_train_val=y_train_val,
    )
    interp_csv_path = results_dir / f"feature_interpretability_{run_ts}.csv"
    interp_df.to_csv(interp_csv_path, index=False)
    logger.info(f"Saved feature interpretability & Odds Ratios -> {interp_csv_path}")

    # 4. Feature Ablation & Sensitivity Analysis [Section 3(c)]
    ref_features = artifacts.get("logistic_regression", {}).get(
        "input_features", list(X_train_val.columns)
    )
    X_test_ref = test_df[ref_features]
    top_raw_features = ["zfygpa", "lsat", "ugpa", "tier", "fam_inc"]
    ablation_df = run_ablation_and_sensitivity(
        artifacts=artifacts,
        X_train_val=X_train_val,
        y_train_val=y_train_val,
        X_test=X_test_ref,
        cv=cv,
        top_features=top_raw_features,
    )
    ablation_csv_path = results_dir / f"ablation_sensitivity_{run_ts}.csv"
    ablation_df.to_csv(ablation_csv_path, index=False)
    logger.info(f"Saved feature ablation & sensitivity -> {ablation_csv_path}")


if __name__ == "__main__":
    main()
