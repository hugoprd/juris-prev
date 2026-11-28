import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from logs.cmd.logger_config import setup_logger  # noqa: E402

logger = setup_logger("refine_data", save_to_file=True)

PROCESSED_DIR = Path("data/processed")
REFINED_DIR = Path("data/refined")

CONT_COLS = ["lsat", "ugpa", "zfygpa", "age"]
ORD_COLS = ["tier", "fam_inc"]
BIN_COLS = ["fulltime"]
ENGINEERED_COLS = ["academic_momentum", "lsat_ugpa_ratio"]
SCALE_COLS = CONT_COLS + ORD_COLS + ENGINEERED_COLS
FEATURE_COLS = SCALE_COLS + BIN_COLS

SENSITIVE_COLS = ["race1", "gender", "fam_inc", "age"]
TARGET_COL = "target_risk"


class JurisPrevPreprocessor(BaseEstimator, TransformerMixin):
    """
    Stateless-safe scikit-learn transformer that applies clipping, median/mode
    imputation, feature engineering, and z-score standardization strictly inside
    each training split/fold.
    """

    def __init__(self) -> None:
        pass

    @staticmethod
    def _clip_bounds(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["age"] = out["age"].clip(lower=17.0, upper=85.0)
        out["ugpa"] = out["ugpa"].clip(lower=0.0, upper=4.0)

        return out

    def _add_engineered_features(
        self,
        num_ord_df: pd.DataFrame,
        bin_df: pd.DataFrame,
    ) -> pd.DataFrame:
        out = pd.concat([num_ord_df, bin_df], axis=1)

        lsat_mean, lsat_std = self.admission_stats_["lsat"]
        ugpa_mean, ugpa_std = self.admission_stats_["ugpa"]

        z_lsat = (out["lsat"] - lsat_mean) / lsat_std
        z_ugpa = (out["ugpa"] - ugpa_mean) / ugpa_std

        out["academic_momentum"] = out["zfygpa"] - ((z_lsat + z_ugpa) / 2.0)
        out["lsat_ugpa_ratio"] = out["lsat"] / (out["ugpa"] + 0.5)

        return out

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
    ) -> "JurisPrevPreprocessor":
        df = self._clip_bounds(X)
        num_ord_cols = CONT_COLS + ORD_COLS

        self.num_imputer_ = SimpleImputer(strategy="median")
        self.bin_imputer_ = SimpleImputer(strategy="most_frequent")

        num_ord_imp = pd.DataFrame(
            np.asarray(self.num_imputer_.fit_transform(df[num_ord_cols])),
            columns=num_ord_cols,
            index=df.index,
        )
        bin_imp = pd.DataFrame(
            np.asarray(self.bin_imputer_.fit_transform(df[BIN_COLS])),
            columns=BIN_COLS,
            index=df.index,
        )

        lsat_std = float(num_ord_imp["lsat"].std(ddof=0)) or 1.0
        ugpa_std = float(num_ord_imp["ugpa"].std(ddof=0)) or 1.0
        self.admission_stats_: dict[str, tuple[float, float]] = {
            "lsat": (float(num_ord_imp["lsat"].mean()), lsat_std),
            "ugpa": (float(num_ord_imp["ugpa"].mean()), ugpa_std),
        }

        feat_df = self._add_engineered_features(num_ord_imp, bin_imp)

        self.scaler_ = StandardScaler()
        self.scaler_.fit(feat_df[SCALE_COLS])
        self.feature_names_out_ = list(FEATURE_COLS)

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._clip_bounds(X)
        num_ord_cols = CONT_COLS + ORD_COLS

        num_ord_imp = pd.DataFrame(
            np.asarray(self.num_imputer_.transform(df[num_ord_cols])),
            columns=num_ord_cols,
            index=df.index,
        )
        bin_imp = pd.DataFrame(
            np.asarray(self.bin_imputer_.transform(df[BIN_COLS])),
            columns=BIN_COLS,
            index=df.index,
        )

        feat_df = self._add_engineered_features(num_ord_imp, bin_imp)

        scaled_df = pd.DataFrame(
            np.asarray(self.scaler_.transform(feat_df[SCALE_COLS])),
            columns=SCALE_COLS,
            index=df.index,
        )
        bin_clean = bin_imp[BIN_COLS].astype(int)

        return pd.concat([scaled_df, bin_clean], axis=1)

    def get_feature_names_out(
        self,
        input_features: list[str] | None = None,
    ) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)


def main(in_dir: Path = PROCESSED_DIR, out_dir: Path = REFINED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    splits: dict[str, pd.DataFrame] = {
        "train_val": pd.read_csv(in_dir / "pre_train_val.csv"),
        "test": pd.read_csv(in_dir / "pre_test.csv"),
    }

    # 1. Impute categorical sensitive columns using train_val mode for fairness audits
    sens_cat_cols = ["race1", "gender"]
    sens_imputer = SimpleImputer(strategy="most_frequent")
    splits["train_val"].loc[:, sens_cat_cols] = np.asarray(
        sens_imputer.fit_transform(splits["train_val"][sens_cat_cols])
    )
    splits["test"].loc[:, sens_cat_cols] = np.asarray(
        sens_imputer.transform(splits["test"][sens_cat_cols])
    )

    # 2. Fit full feature refinement pipeline exclusively on train_val (90%)
    preprocessor = JurisPrevPreprocessor()
    preprocessor.fit(splits["train_val"])

    # 3. Export aligned sensitive attributes and refined feature matrices
    for name, df in splits.items():
        sens_export = df[SENSITIVE_COLS + [TARGET_COL]].copy()
        sens_export["age"] = sens_export["age"].clip(lower=17.0, upper=85.0)
        sens_export.to_csv(out_dir / f"sensitive_{name}.csv", index=False)

        X_refined = preprocessor.transform(df).reset_index(drop=True)
        y_refined = df[[TARGET_COL]].astype(int).reset_index(drop=True)

        refined_df = pd.concat([X_refined, y_refined], axis=1)
        refined_df.to_csv(out_dir / f"{name}.csv", index=False)

    logger.info(
        f"Refine concluded -> {len(FEATURE_COLS)} features | "
        f"train_val: {len(splits['train_val'])}, test: {len(splits['test'])}"
    )


if __name__ == "__main__":
    main()
