"""Leakage-free within-fold preprocessing and tuned survival/binary estimators.

Every transformer and inner-CV hyperparameter search executes strictly inside
each outer training fold when encapsulated in ``sklearn.pipeline.Pipeline``.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier, XGBRegressor

from core.survival_metrics import harrell_c_index


def _cox_univariate_zscores(X: np.ndarray, time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Fast vectorized Cox partial-likelihood score |Z| per feature."""
    order = np.argsort(time, kind="mergesort")
    Xs = X[order]
    es = event[order] == 1.0

    # Reverse cumulative sums for risk sets R(t_i) = {j : t_j >= t_i}
    X_rev = Xs[::-1]
    n_risk = np.arange(1, len(Xs) + 1, dtype=np.float64)[:, None]
    csum_x = np.cumsum(X_rev, axis=0)
    csum_x2 = np.cumsum(X_rev**2, axis=0)

    mean_risk = (csum_x / n_risk)[::-1]
    var_risk = np.maximum((csum_x2 / n_risk)[::-1] - mean_risk**2, 1e-12)

    num = np.sum(Xs[es] - mean_risk[es], axis=0)
    den = np.sqrt(np.maximum(np.sum(var_risk[es], axis=0), 1e-12))
    z = np.abs(num / den)
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def _binary_univariate_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fast vectorized absolute point-biserial correlation |r| per feature."""
    yc = y - np.mean(y)
    Xc = X - np.mean(X, axis=0, keepdims=True)
    num = np.sum(Xc * yc[:, None], axis=0)
    den = np.sqrt(np.sum(Xc**2, axis=0) * max(float(np.sum(yc**2)), 1e-12))
    r = np.abs(num / np.maximum(den, 1e-12))
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)


def _greedy_collinearity_prune(
    X: np.ndarray, scores: np.ndarray, max_corr: float = 0.90
) -> np.ndarray:
    """Keep features in descending score order dropping any with |r| > max_corr."""
    if X.shape[1] <= 1:
        return np.arange(X.shape[1], dtype=int)
    corr = np.abs(np.corrcoef(X, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    order = np.argsort(-scores, kind="mergesort")
    kept: list[int] = []
    for idx in order:
        if not kept or np.all(corr[idx, kept] <= max_corr):
            kept.append(int(idx))
    return np.asarray(kept, dtype=int)


class TierFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Within-fold block-balanced preprocessor for M0–M4 ablation tiers."""

    def __init__(
        self,
        m0_cols: list[str],
        rad_cols: list[str] | None = None,
        disc_cols: list[str] | None = None,
        task: str = "survival",
        k_pre: int = 200,
        max_corr: float = 0.90,
    ) -> None:
        self.m0_cols = m0_cols
        self.rad_cols = rad_cols or []
        self.disc_cols = disc_cols or []
        self.task = task
        self.k_pre = k_pre
        self.max_corr = max_corr

    def _fit_simple_block(
        self, df: pd.DataFrame, cols: list[str], add_eor_missing: bool = False
    ) -> tuple[np.ndarray, list[str], dict[str, Any]]:
        if not cols:
            return np.empty((len(df), 0), dtype=np.float64), [], {}
        sub = df[cols].copy()
        names = list(cols)
        if add_eor_missing and "eor_gtr" in sub.columns:
            sub["eor_gtr_missing"] = sub["eor_gtr"].isna().astype(np.float64)
            names.append("eor_gtr_missing")

        imp = SimpleImputer(strategy="median")
        X_imp = imp.fit_transform(sub.to_numpy(dtype=np.float64))
        vt = VarianceThreshold(1e-8)
        X_vt = vt.fit_transform(X_imp)
        names_vt = [n for n, keep in zip(names, vt.get_support()) if keep]
        sc = RobustScaler()
        X_sc = sc.fit_transform(X_vt)
        state = {"imp": imp, "vt": vt, "sc": sc, "cols": list(cols), "add_eor_missing": add_eor_missing}
        return X_sc, names_vt, state

    def _transform_simple_block(self, df: pd.DataFrame, state: dict[str, Any]) -> np.ndarray:
        if not state:
            return np.empty((len(df), 0), dtype=np.float64)
        sub = df[state["cols"]].copy()
        if state["add_eor_missing"] and "eor_gtr" in sub.columns:
            sub["eor_gtr_missing"] = sub["eor_gtr"].isna().astype(np.float64)
        X_imp = state["imp"].transform(sub.to_numpy(dtype=np.float64))
        X_vt = state["vt"].transform(X_imp)
        return state["sc"].transform(X_vt)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TierFeaturePreprocessor":
        self.m0_state_: dict[str, Any] = {}
        self.disc_state_: dict[str, Any] = {}
        self.rad_state_: dict[str, Any] = {}

        _, m0_names, self.m0_state_ = self._fit_simple_block(X, self.m0_cols, add_eor_missing=True)
        _, disc_names, self.disc_state_ = self._fit_simple_block(X, self.disc_cols, add_eor_missing=False)

        rad_names_final: list[str] = []
        if self.rad_cols:
            X_rad, rad_names_vt, rad_st = self._fit_simple_block(X, self.rad_cols, add_eor_missing=False)
            if self.task == "survival":
                t_tr = np.abs(y)
                e_tr = (y > 0).astype(np.float64)
                scores = _cox_univariate_zscores(X_rad, t_tr, e_tr)
            else:
                scores = _binary_univariate_scores(X_rad, y)

            k_use = min(self.k_pre, X_rad.shape[1])
            top_idx = np.argsort(-scores, kind="mergesort")[:k_use]
            X_top = X_rad[:, top_idx]
            scores_top = scores[top_idx]
            pruned_rel = _greedy_collinearity_prune(X_top, scores_top, max_corr=self.max_corr)
            final_idx = top_idx[pruned_rel]
            rad_st["final_idx"] = final_idx
            self.rad_state_ = rad_st
            rad_names_final = [rad_names_vt[i] for i in final_idx]

        self.selected_feature_names_ = m0_names + rad_names_final + disc_names
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        parts = [self._transform_simple_block(X, self.m0_state_)]
        if self.rad_state_:
            X_rad = self._transform_simple_block(X, self.rad_state_)
            parts.append(X_rad[:, self.rad_state_["final_idx"]])
        if self.disc_state_:
            parts.append(self._transform_simple_block(X, self.disc_state_))
        return np.hstack(parts)


def _fit_breslow_baseline(time: np.ndarray, event: np.ndarray, log_risk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate Breslow cumulative baseline hazard H0(t) from training fold."""
    order = np.argsort(time, kind="mergesort")
    t_s = time[order]
    e_s = event[order]
    exp_r = np.exp(np.clip(log_risk[order], -20.0, 20.0))

    uniq_ev_t = np.unique(t_s[e_s == 1.0])
    h0_t = [0.0]
    h0_val = [0.0]
    cum_h = 0.0
    for ut in uniq_ev_t:
        d_t = float(np.sum((t_s == ut) & (e_s == 1.0)))
        denom = float(np.sum(exp_r[t_s >= ut]))
        if denom > 0.0:
            cum_h += d_t / denom
        h0_t.append(float(ut))
        h0_val.append(float(cum_h))
    return np.asarray(h0_t, dtype=np.float64), np.asarray(h0_val, dtype=np.float64)


def _eval_breslow_surv(
    h0_t: np.ndarray, h0_val: np.ndarray, log_risk: np.ndarray, eval_times: np.ndarray
) -> np.ndarray:
    idx = np.clip(np.searchsorted(h0_t, eval_times, side="right") - 1, 0, len(h0_val) - 1)
    h0_eval = h0_val[idx]
    exp_r = np.exp(np.clip(log_risk, -20.0, 20.0))
    return np.exp(-np.outer(exp_r, h0_eval))


class PenalizedCoxEstimator(BaseEstimator):
    """Sklearn-compatible ElasticNet/L2 CoxPH wrapper around lifelines.CoxPHFitter."""

    def __init__(
        self,
        random_state: int = 42,
        pen_grid: tuple[float, ...] = (0.05, 0.2, 1.0, 5.0),
        l1_grid: tuple[float, ...] = (0.0, 0.5, 0.9),
    ) -> None:
        self.random_state = random_state
        self.pen_grid = pen_grid
        self.l1_grid = l1_grid

    def _fit_single(self, X: np.ndarray, time: np.ndarray, event: np.ndarray, pen: float, l1: float) -> CoxPHFitter:
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        df["T"] = time
        df["E"] = event
        cph = CoxPHFitter(penalizer=pen, l1_ratio=l1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cph.fit(df, duration_col="T", event_col="E", show_progress=False)
        return cph

    def fit(self, X: np.ndarray, y_signed: np.ndarray) -> "PenalizedCoxEstimator":
        time = np.abs(y_signed)
        event = (y_signed > 0).astype(np.float64)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)

        grid = [(p, l1) for p in self.pen_grid for l1 in self.l1_grid]
        best_score = -np.inf
        best_params = (1.0, 0.0)
        for pen, l1 in grid:
            fold_c = []
            for tr_i, va_i in skf.split(X, event.astype(int)):
                try:
                    m = self._fit_single(X[tr_i], time[tr_i], event[tr_i], pen, l1)
                    pred = m.predict_log_partial_hazard(pd.DataFrame(X[va_i], columns=[f"f{i}" for i in range(X.shape[1])])).to_numpy()
                    fold_c.append(harrell_c_index(time[va_i], event[va_i], pred))
                except Exception:
                    fold_c.append(0.5)
            mean_c = float(np.mean(fold_c))
            if mean_c > best_score:
                best_score = mean_c
                best_params = (pen, l1)

        self.best_params_ = {"penalizer": best_params[0], "l1_ratio": best_params[1]}
        self.model_ = self._fit_single(X, time, event, best_params[0], best_params[1])
        self.coef_ = self.model_.params_.to_numpy(dtype=np.float64)
        log_r_tr = self.predict(X)
        self.h0_t_, self.h0_val_ = _fit_breslow_baseline(time, event, log_r_tr)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        return self.model_.predict_log_partial_hazard(df).to_numpy(dtype=np.float64)

    def predict_survival_function(self, X: np.ndarray, eval_times: np.ndarray) -> np.ndarray:
        return _eval_breslow_surv(self.h0_t_, self.h0_val_, self.predict(X), eval_times)


class XGBCoxEstimator(BaseEstimator):
    """Conservative regularized XGBoost-Cox wrapper with inner-CV tuning & Breslow."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def _make_xgb(self, max_depth: int, n_est: int, reg_lambda: float) -> XGBRegressor:
        return XGBRegressor(
            objective="survival:cox",
            eval_metric="cox-nloglik",
            max_depth=max_depth,
            n_estimators=n_est,
            learning_rate=0.05,
            reg_lambda=reg_lambda,
            reg_alpha=2.0,
            subsample=0.8,
            colsample_bytree=0.5,
            n_jobs=1,
            random_state=self.random_state,
            verbosity=0,
        )

    def fit(self, X: np.ndarray, y_signed: np.ndarray) -> "XGBCoxEstimator":
        time = np.abs(y_signed)
        event = (y_signed > 0).astype(np.float64)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)

        grid = [(d, n, lam) for d in (2, 3) for n in (50, 100) for lam in (5.0, 20.0)]
        best_score = -np.inf
        best_params = (2, 50, 10.0)
        for d, n, lam in grid:
            fold_c = []
            for tr_i, va_i in skf.split(X, event.astype(int)):
                m = self._make_xgb(d, n, lam)
                m.fit(X[tr_i], y_signed[tr_i])
                pred = np.log(np.maximum(m.predict(X[va_i]), 1e-12))
                fold_c.append(harrell_c_index(time[va_i], event[va_i], pred))
            mean_c = float(np.mean(fold_c))
            if mean_c > best_score:
                best_score = mean_c
                best_params = (d, n, lam)

        self.best_params_ = {
            "max_depth": best_params[0],
            "n_estimators": best_params[1],
            "reg_lambda": best_params[2],
        }
        self.model_ = self._make_xgb(*best_params)
        self.model_.fit(X, y_signed)
        self.h0_t_, self.h0_val_ = _fit_breslow_baseline(time, event, self.predict(X))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(self.model_.predict(X), 1e-12)).astype(np.float64)

    def predict_survival_function(self, X: np.ndarray, eval_times: np.ndarray) -> np.ndarray:
        return _eval_breslow_surv(self.h0_t_, self.h0_val_, self.predict(X), eval_times)


class TunedLogisticEstimator(BaseEstimator, ClassifierMixin):
    """ElasticNet LogisticRegression with inner 3-fold CV tuning."""

    def __init__(
        self,
        random_state: int = 42,
        c_grid: tuple[float, ...] = (0.01, 0.05, 0.2, 1.0),
        l1_grid: tuple[float, ...] = (0.0, 0.5, 1.0),
    ) -> None:
        self.random_state = random_state
        self.c_grid = c_grid
        self.l1_grid = l1_grid

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TunedLogisticEstimator":
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        grid = [(c, l1) for c in self.c_grid for l1 in self.l1_grid]
        best_score = -np.inf
        best_params = (0.1, 0.5)
        for c, l1 in grid:
            fold_auc = []
            for tr_i, va_i in skf.split(X, y):
                m = LogisticRegression(
                    C=c, l1_ratio=l1, penalty="elasticnet", solver="saga", max_iter=2000, random_state=self.random_state
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m.fit(X[tr_i], y[tr_i])
                fold_auc.append(roc_auc_score(y[va_i], m.predict_proba(X[va_i])[:, 1]))
            mean_auc = float(np.mean(fold_auc))
            if mean_auc > best_score:
                best_score = mean_auc
                best_params = (c, l1)

        self.best_params_ = {"C": best_params[0], "l1_ratio": best_params[1]}
        self.model_ = LogisticRegression(
            C=best_params[0],
            l1_ratio=best_params[1],
            penalty="elasticnet",
            solver="saga",
            max_iter=3000,
            random_state=self.random_state,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        self.coef_ = self.model_.coef_[0]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)


class TunedXGBClassifier(BaseEstimator, ClassifierMixin):
    """Conservative regularized XGBClassifier with inner 3-fold CV tuning."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def _make_xgb(self, max_depth: int, n_est: int, reg_lambda: float) -> XGBClassifier:
        return XGBClassifier(
            max_depth=max_depth,
            n_estimators=n_est,
            learning_rate=0.05,
            reg_lambda=reg_lambda,
            reg_alpha=2.0,
            subsample=0.8,
            colsample_bytree=0.5,
            n_jobs=1,
            random_state=self.random_state,
            eval_metric="logloss",
            verbosity=0,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TunedXGBClassifier":
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        grid = [(d, n, lam) for d in (2, 3) for n in (50, 100) for lam in (5.0, 20.0)]
        best_score = -np.inf
        best_params = (2, 50, 10.0)
        for d, n, lam in grid:
            fold_auc = []
            for tr_i, va_i in skf.split(X, y):
                m = self._make_xgb(d, n, lam)
                m.fit(X[tr_i], y[tr_i])
                fold_auc.append(roc_auc_score(y[va_i], m.predict_proba(X[va_i])[:, 1]))
            mean_auc = float(np.mean(fold_auc))
            if mean_auc > best_score:
                best_score = mean_auc
                best_params = (d, n, lam)

        self.best_params_ = {
            "max_depth": best_params[0],
            "n_estimators": best_params[1],
            "reg_lambda": best_params[2],
        }
        self.model_ = self._make_xgb(*best_params)
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)
