"""UPenn-GBM-ONLY Biophysical Signal Diagnostic for M3 (L1_H1) before UCSF unblinding.

STRICT BLINDING: Never reads, opens, or touches any UCSF-PDGM file.

Run:
    uv run python projects/p01_gbm_peritumoral/src/phase3a_m3_signal_diagnostic.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import chi2, spearmanr, wilcoxon
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from statsmodels.stats.multitest import multipletests

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from core.feature_pipeline import (  # noqa: E402
    _binary_univariate_scores,
    _cox_univariate_zscores,
    _eval_breslow_surv,
    _fit_breslow_baseline,
)
from core.leakage_guard import assert_pipeline_only  # noqa: E402
from core.survival_metrics import (  # noqa: E402
    binary_classification_metrics,
    harrell_c_index,
    integrated_brier_score,
    ipcw_td_auroc,
    uno_ipcw_c_index,
)

P01 = REPO / "projects/p01_gbm_peritumoral"
PROC = P01 / "data/processed"
REPORTS = P01 / "reports"
UPENN_CLIN = PROC / "upenn_clinical_clean.parquet"
UPENN_DISC = PROC / "upenn_l1h1_discordance.parquet"

PRIMARY_PAIRS = ("FLAIR_MD", "FLAIR_FA", "T2_MD", "T2_FA")
SENS_PAIRS = ("FLAIR_RD", "T2_RD")
ALL_PAIRS = PRIMARY_PAIRS + SENS_PAIRS
IBS_EVAL_TIMES = np.linspace(30.0, 730.0, 24)


def _load_upenn() -> tuple[pd.DataFrame, list[str], list[str]]:
    clin = pd.read_parquet(UPENN_CLIN)
    disc = pd.read_parquet(UPENN_DISC).drop(columns=["cohort", "mask_source"], errors="ignore")
    df = clin.merge(disc, on="patient_id", how="inner")
    assert df["patient_id"].is_unique and len(df) == 430
    df["sex_male"] = (df["sex"] == "M").astype(np.float64)

    m0_cols = [
        "age",
        "sex_male",
        "eor_gtr",
        "NCR_vol_mm3",
        "ED_vol_mm3",
        "ET_vol_mm3",
        "TC_vol_mm3",
        "ED_to_ET_ratio",
        "ED_to_TC_ratio",
    ]
    disc_cols = sorted(
        [c for c in disc.columns if any(c.startswith(f"{p}_") for p in ALL_PAIRS)]
    )
    return df.reset_index(drop=True), m0_cols, disc_cols


def _prep_m0_df(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["age", "sex_male", "eor_gtr", "NCR_vol_mm3", "ED_vol_mm3", "ET_vol_mm3", "ED_to_ET_ratio"]
    out = df[cols].copy()
    out["eor_gtr_missing"] = out["eor_gtr"].isna().astype(np.float64)
    out["eor_gtr"] = out["eor_gtr"].fillna(out["eor_gtr"].median())
    out = pd.DataFrame(StandardScaler().fit_transform(out), columns=out.columns, index=df.index)
    return out


def part1_per_feature_audit(df_os: pd.DataFrame, disc_cols: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Univariate + M0-adjusted LRT + BH-FDR for OS and 12m binary OS."""
    m0_os = _prep_m0_df(df_os)
    df_12m = df_os[df_os["mortality_12m"].notna()].reset_index(drop=True)
    m0_12m = _prep_m0_df(df_12m)

    records: list[dict[str, Any]] = []
    for feat in disc_cols:
        # Continuous OS complete cases for this feature
        ok = df_os[feat].notna()
        sub_m0 = m0_os.loc[ok].copy()
        f_vals = df_os.loc[ok, feat].to_numpy(dtype=np.float64)
        f_std = (f_vals - np.mean(f_vals)) / max(float(np.std(f_vals)), 1e-12)
        t_ok = df_os.loc[ok, "os_days"].to_numpy(dtype=np.float64)
        e_ok = df_os.loc[ok, "event"].to_numpy(dtype=np.float64)

        univ_c = harrell_c_index(t_ok, e_ok, f_std)
        univ_c_oriented = max(univ_c, 1.0 - univ_c)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c_u = CoxPHFitter(penalizer=1e-4)
            c_u.fit(pd.DataFrame({"f": f_std, "T": t_ok, "E": e_ok}), "T", "E", show_progress=False)
            hr_univ = float(np.exp(c_u.params_["f"]))
            p_univ = float(c_u.summary.loc["f", "p"])

            df_null = sub_m0.copy()
            df_null["T"] = t_ok
            df_null["E"] = e_ok
            c_null = CoxPHFitter(penalizer=1e-4)
            c_null.fit(df_null, "T", "E", show_progress=False)

            df_full = df_null.copy()
            df_full["f"] = f_std
            c_full = CoxPHFitter(penalizer=1e-4)
            c_full.fit(df_full, "T", "E", show_progress=False)

        lrt_os = max(0.0, 2.0 * (float(c_full.log_likelihood_) - float(c_null.log_likelihood_)))
        p_adj_os = float(chi2.sf(lrt_os, df=1))
        hr_adj_os = float(np.exp(c_full.params_["f"]))

        r_ed, _ = spearmanr(f_vals, df_os.loc[ok, "ED_vol_mm3"].to_numpy())
        r_et, _ = spearmanr(f_vals, df_os.loc[ok, "ET_vol_mm3"].to_numpy())

        # 12m binary OS
        ok12 = df_12m[feat].notna()
        y12 = df_12m.loc[ok12, "mortality_12m"].to_numpy(dtype=int)
        f12 = df_12m.loc[ok12, feat].to_numpy(dtype=np.float64)
        f12_std = (f12 - np.mean(f12)) / max(float(np.std(f12)), 1e-12)
        auc12 = float(roc_auc_score(y12, f12_std))
        auc12_oriented = max(auc12, 1.0 - auc12)

        X12_null = m0_12m.loc[ok12].to_numpy()
        X12_full = np.column_stack([X12_null, f12_std])
        lr_null = LogisticRegression(C=1e6, max_iter=1000).fit(X12_null, y12)
        lr_full = LogisticRegression(C=1e6, max_iter=1000).fit(X12_full, y12)
        ll_null = -log_loss(y12, lr_null.predict_proba(X12_null), normalize=False)
        ll_full = -log_loss(y12, lr_full.predict_proba(X12_full), normalize=False)
        lrt_12m = max(0.0, 2.0 * (ll_full - ll_null))
        p_adj_12m = float(chi2.sf(lrt_12m, df=1))

        records.append(
            {
                "feature": feat,
                "n_valid_os": int(ok.sum()),
                "univ_c_index": round(univ_c, 4),
                "univ_c_oriented": round(univ_c_oriented, 4),
                "univ_hr": round(hr_univ, 4),
                "univ_p": p_univ,
                "adj_hr_os": round(hr_adj_os, 4),
                "adj_lrt_p_os": p_adj_os,
                "spearman_r_ED_vol": round(float(r_ed), 4),
                "spearman_r_ET_vol": round(float(r_et), 4),
                "univ_auc_12m_oriented": round(auc12_oriented, 4),
                "adj_lrt_p_12m": p_adj_12m,
            }
        )

    p_os = [r["adj_lrt_p_os"] for r in records]
    p_12 = [r["adj_lrt_p_12m"] for r in records]
    q_os = multipletests(p_os, method="fdr_bh")[1]
    q_12 = multipletests(p_12, method="fdr_bh")[1]
    for r, qo, q12 in zip(records, q_os, q_12):
        r["adj_fdr_q_os"] = float(qo)
        r["adj_fdr_q_12m"] = float(q12)

    records.sort(key=lambda r: r["adj_lrt_p_os"])
    summary = {
        "n_features_tested": len(records),
        "os_raw_p_lt_0_05": int(sum(r["adj_lrt_p_os"] < 0.05 for r in records)),
        "os_fdr_q_lt_0_10": int(sum(r["adj_fdr_q_os"] < 0.10 for r in records)),
        "m12_raw_p_lt_0_05": int(sum(r["adj_lrt_p_12m"] < 0.05 for r in records)),
        "m12_fdr_q_lt_0_10": int(sum(r["adj_fdr_q_12m"] < 0.10 for r in records)),
    }
    return records, summary


class ParsimoniousPrep(BaseEstimator, TransformerMixin):
    """Strict within-fold preprocessor for M0_ridge, core slopes, top-K, or quadratic."""

    def __init__(
        self,
        m0_cols: list[str],
        disc_cols: list[str],
        task: str = "survival",
        top_k: int | None = None,
        add_quadratic: bool = False,
    ) -> None:
        self.m0_cols = m0_cols
        self.disc_cols = disc_cols
        self.task = task
        self.top_k = top_k
        self.add_quadratic = add_quadratic

    def _build_df(self, X: pd.DataFrame) -> pd.DataFrame:
        sub = X[self.m0_cols].copy()
        if "eor_gtr" in sub.columns:
            sub["eor_gtr_missing"] = sub["eor_gtr"].isna().astype(np.float64)
        if self.disc_cols:
            d_sub = X[self.disc_cols].copy()
            if self.add_quadratic:
                for c in self.disc_cols:
                    d_sub[f"{c}__sq"] = d_sub[c] ** 2
            sub = pd.concat([sub, d_sub], axis=1)
        return sub

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "ParsimoniousPrep":
        df_all = self._build_df(X)
        m0_n = len(self.m0_cols) + (1 if "eor_gtr" in self.m0_cols else 0)
        self.imp_ = SimpleImputer(strategy="median")
        X_imp = self.imp_.fit_transform(df_all.to_numpy(dtype=np.float64))
        self.sc_ = RobustScaler()
        X_sc = self.sc_.fit_transform(X_imp)

        if self.top_k is not None and len(self.disc_cols) > self.top_k:
            X_disc = X_sc[:, m0_n:]
            if self.task == "survival":
                scores = _cox_univariate_zscores(X_disc, np.abs(y), (y > 0).astype(np.float64))
            else:
                scores = _binary_univariate_scores(X_disc, y)
            top_rel = np.argsort(-scores, kind="mergesort")[: self.top_k]
            self.keep_idx_ = np.concatenate([np.arange(m0_n), m0_n + top_rel])
        else:
            self.keep_idx_ = np.arange(X_sc.shape[1])
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df_all = self._build_df(X)
        X_imp = self.imp_.transform(df_all.to_numpy(dtype=np.float64))
        X_sc = self.sc_.transform(X_imp)
        return X_sc[:, self.keep_idx_]


class RidgeCoxEstimator(BaseEstimator):
    """Fast L2-Ridge CoxPHFitter (l1_ratio=0.0) with inner 3-fold CV."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def _fit_one(self, X: np.ndarray, t: np.ndarray, e: np.ndarray, pen: float) -> CoxPHFitter:
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        df["T"], df["E"] = t, e
        cph = CoxPHFitter(penalizer=pen, l1_ratio=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cph.fit(df, "T", "E", show_progress=False)
        return cph

    def fit(self, X: np.ndarray, y_signed: np.ndarray) -> "RidgeCoxEstimator":
        t, e = np.abs(y_signed), (y_signed > 0).astype(np.float64)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        best_c, best_pen = -np.inf, 1.0
        for pen in (0.1, 0.5, 2.0, 10.0):
            cs = []
            for tr, va in skf.split(X, e.astype(int)):
                m = self._fit_one(X[tr], t[tr], e[tr], pen)
                pred = m.predict_log_partial_hazard(pd.DataFrame(X[va], columns=[f"f{i}" for i in range(X.shape[1])])).to_numpy()
                cs.append(harrell_c_index(t[va], e[va], pred))
            if float(np.mean(cs)) > best_c:
                best_c, best_pen = float(np.mean(cs)), pen
        self.model_ = self._fit_one(X, t, e, best_pen)
        self.h0_t_, self.h0_val_ = _fit_breslow_baseline(t, e, self.predict(X))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_log_partial_hazard(
            pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        ).to_numpy(dtype=np.float64)

    def predict_survival_function(self, X: np.ndarray, eval_times: np.ndarray) -> np.ndarray:
        return _eval_breslow_surv(self.h0_t_, self.h0_val_, self.predict(X), eval_times)


class RidgeLogitEstimator(BaseEstimator, ClassifierMixin):
    """Fast L2-Ridge LogisticRegression (lbfgs) with inner 3-fold CV."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeLogitEstimator":
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        best_auc, best_c = -np.inf, 0.1
        for c in (0.02, 0.1, 0.5, 2.0):
            aucs = []
            for tr, va in skf.split(X, y):
                m = LogisticRegression(C=c, penalty="l2", solver="lbfgs", max_iter=1000).fit(X[tr], y[tr])
                aucs.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
            if float(np.mean(aucs)) > best_auc:
                best_auc, best_c = float(np.mean(aucs)), c
        self.model_ = LogisticRegression(C=best_c, penalty="l2", solver="lbfgs", max_iter=1000).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)


def _eval_os_job(args: tuple[Any, ...]) -> dict[str, float]:
    tr_i, va_i, df, y_signed, times, events, m0_cols, dcols, top_k, add_sq = args
    pipe = Pipeline([
        ("prep", ParsimoniousPrep(m0_cols, dcols, task="survival", top_k=top_k, add_quadratic=add_sq)),
        ("model", RidgeCoxEstimator(random_state=42)),
    ])
    assert_pipeline_only(pipe)
    pipe.fit(df.iloc[tr_i], y_signed[tr_i])
    risk = pipe.predict(df.iloc[va_i])
    surv = pipe.named_steps["model"].predict_survival_function(
        pipe.named_steps["prep"].transform(df.iloc[va_i]), IBS_EVAL_TIMES
    )
    return {
        "uno_c": uno_ipcw_c_index(times[tr_i], events[tr_i], times[va_i], events[va_i], risk),
        "td_auroc": ipcw_td_auroc(times[tr_i], events[tr_i], times[va_i], events[va_i], risk, 365.0),
        "ibs": integrated_brier_score(times[tr_i], events[tr_i], times[va_i], events[va_i], surv, IBS_EVAL_TIMES),
    }


def _eval_12m_job(args: tuple[Any, ...]) -> dict[str, float]:
    tr_i, va_i, df, y_bin, m0_cols, dcols, top_k, add_sq = args
    pipe = Pipeline([
        ("prep", ParsimoniousPrep(m0_cols, dcols, task="binary", top_k=top_k, add_quadratic=add_sq)),
        ("model", RidgeLogitEstimator(random_state=42)),
    ])
    assert_pipeline_only(pipe)
    pipe.fit(df.iloc[tr_i], y_bin[tr_i])
    prob = pipe.predict_proba(df.iloc[va_i])[:, 1]
    bm = binary_classification_metrics(y_bin[va_i], prob)
    return {"auroc": bm["auroc"], "brier": bm["brier"]}


def part2_parsimonious_cv(df_os: pd.DataFrame, m0_cols: list[str], all_disc_cols: list[str]) -> dict[str, Any]:
    """Run 5x5 Repeated Stratified CV on 5 parsimonious M3 specifications."""
    core_slopes = [f"{p}_{m}_theilsen_slope" for p in PRIMARY_PAIRS for m in ("rho", "nmi")]
    core_s1_slopes = core_slopes + [f"{p}_S1_{m}" for p in PRIMARY_PAIRS for m in ("rho", "nmi")]
    primary_disc_no_valid = [c for c in all_disc_cols if any(c.startswith(f"{p}_") for p in PRIMARY_PAIRS)]

    specs = {
        "M0_ridge": ([], None, False),
        "M3_core_slopes_ridge": (core_slopes, None, False),
        "M3_core_s1_slope_ridge": (core_s1_slopes, None, False),
        "M3_screened_top5_ridge": (primary_disc_no_valid, 5, False),
        "M3_quadratic": (core_slopes, None, True),
    }

    df_12m = df_os[df_os["mortality_12m"].notna()].reset_index(drop=True)
    times = df_os["os_days"].to_numpy(dtype=np.float64)
    events = df_os["event"].to_numpy(dtype=np.float64)
    y_signed = np.where(events == 1.0, times, -times)
    y_bin = df_12m["mortality_12m"].to_numpy(dtype=int)

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    splits_os = list(rskf.split(df_os, events.astype(int)))
    splits_12m = list(rskf.split(df_12m, y_bin))

    os_out, m12_out = {}, {}
    os_vecs, m12_vecs = {}, {}

    for name, (dcols, top_k, add_sq) in specs.items():
        with ProcessPoolExecutor(max_workers=8) as ex:
            res_os = list(ex.map(_eval_os_job, [(tr, va, df_os, y_signed, times, events, m0_cols, dcols, top_k, add_sq) for tr, va in splits_os]))
            res_12 = list(ex.map(_eval_12m_job, [(tr, va, df_12m, y_bin, m0_cols, dcols, top_k, add_sq) for tr, va in splits_12m]))

        uno_v = np.array([r["uno_c"] for r in res_os])
        td_v = np.array([r["td_auroc"] for r in res_os])
        ibs_v = np.array([r["ibs"] for r in res_os])
        auc_v = np.array([r["auroc"] for r in res_12])
        bri_v = np.array([r["brier"] for r in res_12])
        os_vecs[name], m12_vecs[name] = uno_v, auc_v

        os_out[name] = {
            "uno_c_mean": round(float(np.mean(uno_v)), 4),
            "uno_c_sd": round(float(np.std(uno_v, ddof=1)), 4),
            "td_auroc_mean": round(float(np.mean(td_v)), 4),
            "ibs_mean": round(float(np.mean(ibs_v)), 4),
        }
        m12_out[name] = {
            "auroc_mean": round(float(np.mean(auc_v)), 4),
            "auroc_sd": round(float(np.std(auc_v, ddof=1)), 4),
            "brier_mean": round(float(np.mean(bri_v)), 4),
        }

    for name in specs:
        if name == "M0_ridge":
            os_out[name]["p_vs_M0"] = None
            m12_out[name]["p_vs_M0"] = None
        else:
            os_out[name]["delta_vs_M0"] = round(float(np.mean(os_vecs[name] - os_vecs["M0_ridge"])), 4)
            os_out[name]["p_vs_M0"] = float(wilcoxon(os_vecs[name] - os_vecs["M0_ridge"])[1])
            m12_out[name]["delta_vs_M0"] = round(float(np.mean(m12_vecs[name] - m12_vecs["M0_ridge"])), 4)
            m12_out[name]["p_vs_M0"] = float(wilcoxon(m12_vecs[name] - m12_vecs["M0_ridge"])[1])

    return {"os_5x5_cv": os_out, "m12_5x5_cv": m12_out}


def main() -> None:
    t0 = time.perf_counter()
    REPORTS.mkdir(parents=True, exist_ok=True)
    df_os, m0_cols, disc_cols = _load_upenn()

    per_feat, feat_summary = part1_per_feature_audit(df_os, disc_cols)
    cv_res = part2_parsimonious_cv(df_os, m0_cols, disc_cols)

    out = {
        "ucsf_accessed": False,
        "n_upenn_os": int(len(df_os)),
        "n_upenn_12m": int(df_os["mortality_12m"].notna().sum()),
        "part1_summary": feat_summary,
        "part1_top15_by_os_adj_p": per_feat[:15],
        "part1_all_features": per_feat,
        "part2_parsimonious_cv": cv_res,
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = REPORTS / "phase3a_m3_signal_diagnostic.json"
    out_path.write_text(json.dumps(out, indent=2))

    print("=" * 92)
    print(f"PHASE 3A M3 BIOPHYSICAL SIGNAL DIAGNOSTIC (UPenn-GBM ONLY, ucsf_accessed=False) | {out['wall_clock_sec']}s")
    print("=" * 92)
    print(f"Tested={feat_summary['n_features_tested']} | OS adj p<0.05: {feat_summary['os_raw_p_lt_0_05']}, FDR q<0.10: {feat_summary['os_fdr_q_lt_0_10']} | 12m adj p<0.05: {feat_summary['m12_raw_p_lt_0_05']}, FDR q<0.10: {feat_summary['m12_fdr_q_lt_0_10']}")
    print("\nTop 12 Discordance Features by M0-Adjusted OS LRT p-value:")
    print(f"{'Feature':<34} {'UnivC':>6} {'AdjHR':>7} {'Adj_p':>9} {'FDR_q':>8} {'r_EDvol':>8}")
    for r in per_feat[:12]:
        print(f"{r['feature']:<34} {r['univ_c_oriented']:>6.4f} {r['adj_hr_os']:>7.3f} {r['adj_lrt_p_os']:>9.4g} {r['adj_fdr_q_os']:>8.4f} {r['spearman_r_ED_vol']:>8.3f}")

    print("\nParsimonious 5x5 CV Comparison (Ridge, NO S_valid):")
    print(f"{'Model':<26} {'UnoC (mean+/-sd)':>18} {'tdAUC':>7} {'IBS':>7} {'p_OS':>8} | {'12mAUROC':>17} {'Brier':>7} {'p_12m':>8}")
    for mname in cv_res["os_5x5_cv"]:
        o = cv_res["os_5x5_cv"][mname]
        b = cv_res["m12_5x5_cv"][mname]
        po = "-" if o["p_vs_M0"] is None else f"{o['p_vs_M0']:.4f}"
        pb = "-" if b["p_vs_M0"] is None else f"{b['p_vs_M0']:.4f}"
        print(f"{mname:<26} {o['uno_c_mean']:.4f}+/-{o['uno_c_sd']:.4f}   {o['td_auroc_mean']:>7.4f} {o['ibs_mean']:>7.4f} {po:>8} | {b['auroc_mean']:.4f}+/-{b['auroc_sd']:.4f} {b['brier_mean']:>7.4f} {pb:>8}")
    print("=" * 92)


if __name__ == "__main__":
    main()
