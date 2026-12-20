"""Importable PawSponsorEnsemble model class for clean joblib serialization."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.care_economics import CLASS_EXPECTED_DAYS
from src.features import PetTabularFeatureEngineer, extract_clean_text


class PawSponsorEnsemble:
    """Zero-API-cost ensemble predicting:
    1) Long-stay risk P(AdoptionSpeed == 4, i.e. >100 days unadopted)
    2) 5-class AdoptionSpeed probabilities & Expected Shelter Care-Days
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.fe = PetTabularFeatureEngineer()
        self.tfidf = TfidfVectorizer(
            max_features=4000,
            ngram_range=(1, 2),
            min_df=3,
            sublinear_tf=True,
            stop_words="english",
        )
        self.svd = TruncatedSVD(n_components=24, random_state=random_state)
        self.scaler = StandardScaler()
        self.lr_joint = LogisticRegression(C=0.4, max_iter=500, random_state=random_state)
        self.hgb_bin = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=random_state,
        )
        self.hgb_multi = HistGradientBoostingClassifier(
            max_iter=160,
            learning_rate=0.045,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=random_state,
        )
        self.calibrator: IsotonicRegression | None = None
        self.blend_weight_hgb = 0.65

    def _build_matrices(self, df: pd.DataFrame, fit: bool = False):
        if fit:
            X_tab = self.fe.fit_transform(df)
            X_txt_tfidf = self.tfidf.fit_transform(extract_clean_text(df))
            X_svd = self.svd.fit_transform(X_txt_tfidf)
            X_tab_scaled = self.scaler.fit_transform(X_tab.values)
        else:
            X_tab = self.fe.transform(df)
            X_txt_tfidf = self.tfidf.transform(extract_clean_text(df))
            X_svd = self.svd.transform(X_txt_tfidf)
            X_tab_scaled = self.scaler.transform(X_tab.values)

        X_dense = np.hstack([X_tab.values, X_svd])
        X_joint_sparse = hstack([csr_matrix(X_tab_scaled), X_txt_tfidf]).tocsr()
        return X_tab, X_dense, X_joint_sparse

    def fit(
        self,
        df: pd.DataFrame,
        y_speed: np.ndarray,
        oof_raw_probs: np.ndarray | None = None,
        oof_y_bin: np.ndarray | None = None,
        fit_multi: bool = True,
    ) -> "PawSponsorEnsemble":
        y_bin = (y_speed == 4).astype(int)
        _, X_dense, X_joint_sparse = self._build_matrices(df, fit=True)
        self.lr_joint.fit(X_joint_sparse, y_bin)
        self.hgb_bin.fit(X_dense, y_bin)
        if fit_multi:
            self.hgb_multi.fit(X_dense, y_speed)
        if oof_raw_probs is not None and oof_y_bin is not None:
            iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
            iso.fit(oof_raw_probs, oof_y_bin)
            self.calibrator = iso
        return self

    def predict_raw_binary(self, df: pd.DataFrame) -> np.ndarray:
        _, X_dense, X_joint_sparse = self._build_matrices(df, fit=False)
        p_lr = self.lr_joint.predict_proba(X_joint_sparse)[:, 1]
        p_hgb = self.hgb_bin.predict_proba(X_dense)[:, 1]
        return self.blend_weight_hgb * p_hgb + (1.0 - self.blend_weight_hgb) * p_lr

    def predict_full(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        _, X_dense, X_joint_sparse = self._build_matrices(df, fit=False)
        p_lr = self.lr_joint.predict_proba(X_joint_sparse)[:, 1]
        p_hgb = self.hgb_bin.predict_proba(X_dense)[:, 1]
        p_raw = self.blend_weight_hgb * p_hgb + (1.0 - self.blend_weight_hgb) * p_lr
        p_cal = self.calibrator.transform(p_raw) if self.calibrator is not None else p_raw
        p_multi = self.hgb_multi.predict_proba(X_dense)
        exp_days = p_multi @ np.array(CLASS_EXPECTED_DAYS, dtype=float)
        return {
            "p_long_stay": p_cal,
            "p_long_stay_raw": p_raw,
            "p_speed_probs": p_multi,
            "expected_days": exp_days,
        }
