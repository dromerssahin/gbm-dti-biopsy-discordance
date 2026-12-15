"""Round 1 Revision Sensitivity Analyses (A1-A3): Read-Only Statistical Audits.

Operates strictly read-only on locally regenerated processed cohort tables and locked Phase 3B
predictions under projects/p01_gbm_peritumoral/. Writes aggregate outputs to outputs/r1_sensitivity/.

Analyses:
  A1: Age- and EOR-adjusted prior-biopsy interaction + case-mix / EOR-stratified sensitivity
  A2: Censored (<365d) vs. included UCSF baseline comparison + marginal KM IPCW 12-month sensitivity
  A3: DCA net-benefit 95% bootstrap CIs (1,000x) + Control 1 patient-level bootstrap (500x)

Run from the repository root:
    uv run --no-sync python -m scripts.r1_sensitivity_a1_a3
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy.stats import chi2, fisher_exact, ks_2samp, mannwhitneyu, norm, wasserstein_distance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

# Portable repository-relative paths
REPO = Path(__file__).resolve().parents[1]
UPSTREAM_P01 = REPO / "projects/p01_gbm_peritumoral"
UPSTREAM_PROC = UPSTREAM_P01 / "data/processed"
UPSTREAM_FREEZE = UPSTREAM_P01 / "outputs/frozen_models_p3a"
UPSTREAM_P3B = UPSTREAM_P01 / "outputs/phase3b_results"
OUT_DIR = REPO / "outputs/r1_sensitivity"

sys.path.insert(0, str(REPO))
from core.feature_pipeline import (  # noqa: E402
    PenalizedCoxEstimator,
    TierFeaturePreprocessor,
    TunedLogisticEstimator,
    TunedXGBClassifier,
)
from core.leakage_guard import assert_patient_disjoint, assert_pipeline_only  # noqa: E402
from core.survival_metrics import (  # noqa: E402
    CensoringKM,
    binary_classification_metrics,
    decision_curve_net_benefit,
    harrell_c_index,
    integrated_brier_score,
    ipcw_td_auroc,
    uno_ipcw_c_index,
)

IBS_EVAL_TIMES = np.linspace(30.0, 730.0, 24)
PRIMARY_PAIRS = ("FLAIR_MD", "FLAIR_FA", "T2_MD", "T2_FA")


# ---------------------------------------------------------------------------
# Shared Helpers (mirroring phase3b_locked_ucsf_validation.py verbatim)
# ---------------------------------------------------------------------------

def _load_cohorts() -> tuple[pd.DataFrame, pd.DataFrame]:
    def _prep(prefix: str) -> pd.DataFrame:
        clin = pd.read_parquet(UPSTREAM_PROC / f"{prefix}_clinical_clean.parquet")
        disc = pd.read_parquet(UPSTREAM_PROC / f"{prefix}_l1h1_discordance.parquet").drop(
            columns=["cohort", "mask_source"], errors="ignore"
        )
        rad = pd.read_parquet(UPSTREAM_PROC / f"{prefix}_m1_m2_ibsi_radiomics.parquet").drop(
            columns=["cohort", "mask_source"], errors="ignore"
        )
        df = clin.merge(disc, on="patient_id", how="inner").merge(rad, on="patient_id", how="inner")
        df["sex_male"] = (df["sex"] == "M").astype(np.float64)
        return df.reset_index(drop=True)

    df_up = _prep("upenn")
    df_uc = _prep("ucsf")
    assert_patient_disjoint(df_up["patient_id"], df_uc["patient_id"])
    assert len(df_up) == 430 and len(df_uc) == 355
    assert int(df_uc["mortality_12m"].notna().sum()) == 283
    return df_up, df_uc


def _precompute_uno_matrices(
    times: np.ndarray, events: np.ndarray, risks_dict: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    km_c = CensoringKM().fit(times, events)
    g_left = km_c.predict(times, left_limit=True, min_prob=1e-4)
    tau = float(np.max(times[events == 1.0])) if np.any(events == 1.0) else float(np.max(times))

    ti = times[:, None]
    tj = times[None, :]
    ei = events[:, None]
    ej = events[None, :]

    comp = ((ei == 1.0) & (ti <= tau)) & ((ti < tj) | ((ti == tj) & (ej == 0.0)))
    w = (1.0 / (g_left[:, None] ** 2)) * comp.astype(np.float64)

    conc_mats: dict[str, np.ndarray] = {}
    for mname, r in risks_dict.items():
        ri = r[:, None]
        rj = r[None, :]
        conc_mats[mname] = ((ri > rj).astype(np.float64) + 0.5 * (ri == rj).astype(np.float64)) * w
    return w, conc_mats


def _bootstrap_uno_ci_and_contrasts(
    times: np.ndarray,
    events: np.ndarray,
    risks_dict: dict[str, np.ndarray],
    contrasts: list[tuple[str, str]],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    w, conc_mats = _precompute_uno_matrices(times, events, risks_dict)
    n = len(times)
    rng = np.random.default_rng(seed)

    point = {
        m: float(np.sum(conc_mats[m]) / np.sum(w)) if np.sum(w) > 0 else float("nan")
        for m in risks_dict
    }
    boot_vals = {m: np.empty(n_boot, dtype=np.float64) for m in risks_dict}

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        den_b = float(np.sum(w[np.ix_(idx, idx)]))
        if den_b <= 0:
            for m in risks_dict:
                boot_vals[m][b] = np.nan
            continue
        for m in risks_dict:
            boot_vals[m][b] = float(np.sum(conc_mats[m][np.ix_(idx, idx)])) / den_b

    ci_out = {}
    for m, arr in boot_vals.items():
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        ci_out[m] = {"uno_c": round(point[m], 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}

    con_out = {}
    for a, b_mod in contrasts:
        diff = boot_vals[a] - boot_vals[b_mod]
        diff_ok = diff[np.isfinite(diff)]
        lo, hi = np.percentile(diff_ok, [2.5, 97.5])
        p_two = 2.0 * min(float(np.mean(diff_ok <= 0.0)), float(np.mean(diff_ok >= 0.0)))
        con_out[f"{a}_minus_{b_mod}"] = {
            "delta_uno_c": round(point[a] - point[b_mod], 4),
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
            "p_boot_two_sided": round(min(1.0, p_two), 5),
        }
    return ci_out, con_out


def _delong_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _delong_roc_variance(y_true: np.ndarray, preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos_idx = y_true == 1
    neg_idx = y_true == 0
    m = int(np.sum(pos_idx))
    n = int(np.sum(neg_idx))
    k = preds.shape[0]
    tx = np.empty((k, m), dtype=np.float64)
    ty = np.empty((k, n), dtype=np.float64)
    tz = np.empty((k, m + n), dtype=np.float64)
    ordered_preds = np.concatenate([preds[:, pos_idx], preds[:, neg_idx]], axis=1)
    for r in range(k):
        tx[r] = _delong_midrank(ordered_preds[r, :m])
        ty[r] = _delong_midrank(ordered_preds[r, m:])
        tz[r] = _delong_midrank(ordered_preds[r, :])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01) if k > 1 else np.array([[np.var(v01, ddof=1)]])
    sy = np.cov(v10) if k > 1 else np.array([[np.var(v10, ddof=1)]])
    cov = sx / m + sy / n
    return aucs, cov


def _delong_auroc_ci_and_contrasts(
    y_true: np.ndarray,
    probs_dict: dict[str, np.ndarray],
    contrasts: list[tuple[str, str]],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    names = list(probs_dict.keys())
    mat = np.vstack([probs_dict[k] for k in names])
    aucs, cov = _delong_roc_variance(y_true, mat)
    idx_map = {name: i for i, name in enumerate(names)}
    ci_out = {}
    for i, name in enumerate(names):
        se = float(np.sqrt(max(cov[i, i], 1e-12)))
        ci_out[name] = {
            "auroc": round(float(aucs[i]), 4),
            "ci_low": round(float(aucs[i] - 1.96 * se), 4),
            "ci_high": round(float(aucs[i] + 1.96 * se), 4),
        }
    con_out = {}
    for a, b_mod in contrasts:
        ia, ib = idx_map[a], idx_map[b_mod]
        diff = float(aucs[ia] - aucs[ib])
        var_d = float(cov[ia, ia] + cov[ib, ib] - 2.0 * cov[ia, ib])
        se_d = float(np.sqrt(max(var_d, 1e-12)))
        z = diff / se_d
        p_val = float(2.0 * norm.sf(abs(z)))
        con_out[f"{a}_minus_{b_mod}"] = {
            "delta_auroc": round(diff, 4),
            "ci_low": round(diff - 1.96 * se_d, 4),
            "ci_high": round(diff + 1.96 * se_d, 4),
            "delong_p": round(p_val, 5),
        }
    return ci_out, con_out


def _ipcw_brier_at_t(
    times: np.ndarray, events: np.ndarray, prob_event_by_t: np.ndarray, t_eval: float = 365.0
) -> float:
    """Graf et al. (1999) IPCW Brier score at fixed horizon t_eval for mortality probability."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.float64)
    p_death = np.asarray(prob_event_by_t, dtype=np.float64)
    km_c = CensoringKM().fit(t, e)
    g_left = km_c.predict(t, left_limit=True, min_prob=1e-4)
    g_t = float(km_c.predict(np.array([t_eval]), left_limit=False, min_prob=1e-4)[0])
    case = (t <= t_eval) & (e == 1.0)
    ctrl = t > t_eval
    contrib = np.zeros(len(t), dtype=np.float64)
    contrib[case] = ((1.0 - p_death[case]) ** 2) / g_left[case]
    contrib[ctrl] = ((0.0 - p_death[ctrl]) ** 2) / g_t
    return float(np.mean(contrib))


# ---------------------------------------------------------------------------
# A1: Age- & EOR-Adjusted Prior-Biopsy Interaction + Case-Mix Sensitivity
# ---------------------------------------------------------------------------

def run_a1_biopsy_casemix(df_uc: pd.DataFrame) -> dict[str, Any]:
    print("\n=== Running A1: Age- & EOR-Adjusted Biopsy Interaction + Case-Mix ===", flush=True)
    preds = pd.read_parquet(UPSTREAM_P3B / "ucsf_locked_predictions.parquet")
    df = preds.merge(
        df_uc[["patient_id", "age", "sex_male", "eor_gtr", "mgmt_status"]],
        on="patient_id",
        how="inner",
    )
    assert len(df) == 355
    df["bio"] = (df["biopsy_prior_to_imaging"] == "Yes").astype(np.float64)
    df["age_z"] = (df["age"] - df["age"].mean()) / df["age"].std(ddof=1)
    df["eor_gtr"] = df["eor_gtr"].astype(np.float64)

    models = ["M0", "M1", "M2", "M3_clean_ridge", "M4_clean"]
    cox_out: dict[str, Any] = {}
    logit_out: dict[str, Any] = {}

    for m in models:
        lp = df[f"os_lp_{m}"].to_numpy(dtype=np.float64)
        # Unadjusted Cox
        d_un = pd.DataFrame({"lp": lp, "bio": df["bio"], "lp_x_bio": lp * df["bio"], "T": df["os_days"], "E": df["event"]})
        d_un_null = d_un.drop(columns=["lp_x_bio"])
        # Age + EOR adjusted Cox
        d_adj = pd.DataFrame({
            "lp": lp, "bio": df["bio"], "lp_x_bio": lp * df["bio"],
            "age_z": df["age_z"], "eor_gtr": df["eor_gtr"],
            "T": df["os_days"], "E": df["event"],
        })
        d_adj_null = d_adj.drop(columns=["lp_x_bio"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c_un = CoxPHFitter(penalizer=1e-4).fit(d_un, "T", "E", show_progress=False)
            c_un0 = CoxPHFitter(penalizer=1e-4).fit(d_un_null, "T", "E", show_progress=False)
            c_adj = CoxPHFitter(penalizer=1e-4).fit(d_adj, "T", "E", show_progress=False)
            c_adj0 = CoxPHFitter(penalizer=1e-4).fit(d_adj_null, "T", "E", show_progress=False)

        lrt_un = max(0.0, 2.0 * float(c_un.log_likelihood_ - c_un0.log_likelihood_))
        lrt_adj = max(0.0, 2.0 * float(c_adj.log_likelihood_ - c_adj0.log_likelihood_))

        cox_out[m] = {
            "unadjusted": {
                "coef_lp": round(float(c_un.params_["lp"]), 4),
                "coef_interaction": round(float(c_un.params_["lp_x_bio"]), 4),
                "se": round(float(c_un.standard_errors_["lp_x_bio"]), 4),
                "ci_low": round(float(c_un.confidence_intervals_.loc["lp_x_bio"].iloc[0]), 4),
                "ci_high": round(float(c_un.confidence_intervals_.loc["lp_x_bio"].iloc[1]), 4),
                "wald_p": round(float(c_un.summary.loc["lp_x_bio", "p"]), 5),
                "lrt_stat": round(lrt_un, 4),
                "lrt_p": round(float(chi2.sf(lrt_un, df=1)), 5),
            },
            "age_eor_adjusted": {
                "coef_lp": round(float(c_adj.params_["lp"]), 4),
                "coef_bio": round(float(c_adj.params_["bio"]), 4),
                "coef_age_z": round(float(c_adj.params_["age_z"]), 4),
                "coef_eor_gtr": round(float(c_adj.params_["eor_gtr"]), 4),
                "coef_interaction": round(float(c_adj.params_["lp_x_bio"]), 4),
                "se": round(float(c_adj.standard_errors_["lp_x_bio"]), 4),
                "ci_low": round(float(c_adj.confidence_intervals_.loc["lp_x_bio"].iloc[0]), 4),
                "ci_high": round(float(c_adj.confidence_intervals_.loc["lp_x_bio"].iloc[1]), 4),
                "wald_p": round(float(c_adj.summary.loc["lp_x_bio", "p"]), 5),
                "lrt_stat": round(lrt_adj, 4),
                "lrt_p": round(float(chi2.sf(lrt_adj, df=1)), 5),
            },
        }

        # 12-Month Logistic Interaction (N=283)
        df12 = df[df["mortality_12m"].notna()].reset_index(drop=True)
        y12 = df12["mortality_12m"].to_numpy(dtype=np.float64)
        p12 = np.clip(df12[f"m12_prob_{m}"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        logit_p = np.log(p12 / (1.0 - p12))
        bio12 = df12["bio"].to_numpy(dtype=np.float64)
        age12 = df12["age_z"].to_numpy(dtype=np.float64)
        eor12 = df12["eor_gtr"].to_numpy(dtype=np.float64)

        X_un = sm.add_constant(pd.DataFrame({"logit_p": logit_p, "bio": bio12, "inter": logit_p * bio12}))
        X_un0 = X_un.drop(columns=["inter"])
        X_adj = sm.add_constant(pd.DataFrame({
            "logit_p": logit_p, "bio": bio12, "inter": logit_p * bio12,
            "age_z": age12, "eor_gtr": eor12,
        }))
        X_adj0 = X_adj.drop(columns=["inter"])

        fit_un = sm.Logit(y12, X_un).fit(disp=False)
        fit_un0 = sm.Logit(y12, X_un0).fit(disp=False)
        fit_adj = sm.Logit(y12, X_adj).fit(disp=False)
        fit_adj0 = sm.Logit(y12, X_adj0).fit(disp=False)

        lrt_l_un = max(0.0, 2.0 * float(fit_un.llf - fit_un0.llf))
        lrt_l_adj = max(0.0, 2.0 * float(fit_adj.llf - fit_adj0.llf))

        ci_un = fit_un.conf_int().loc["inter"]
        ci_adj = fit_adj.conf_int().loc["inter"]
        logit_out[m] = {
            "unadjusted": {
                "coef_logit_p": round(float(fit_un.params["logit_p"]), 4),
                "coef_interaction": round(float(fit_un.params["inter"]), 4),
                "se": round(float(fit_un.bse["inter"]), 4),
                "ci_low": round(float(ci_un.iloc[0]), 4),
                "ci_high": round(float(ci_un.iloc[1]), 4),
                "wald_p": round(float(fit_un.pvalues["inter"]), 5),
                "lrt_stat": round(lrt_l_un, 4),
                "lrt_p": round(float(chi2.sf(lrt_l_un, df=1)), 5),
            },
            "age_eor_adjusted": {
                "coef_logit_p": round(float(fit_adj.params["logit_p"]), 4),
                "coef_bio": round(float(fit_adj.params["bio"]), 4),
                "coef_age_z": round(float(fit_adj.params["age_z"]), 4),
                "coef_eor_gtr": round(float(fit_adj.params["eor_gtr"]), 4),
                "coef_interaction": round(float(fit_adj.params["inter"]), 4),
                "se": round(float(fit_adj.bse["inter"]), 4),
                "ci_low": round(float(ci_adj.iloc[0]), 4),
                "ci_high": round(float(ci_adj.iloc[1]), 4),
                "wald_p": round(float(fit_adj.pvalues["inter"]), 5),
                "lrt_stat": round(lrt_l_adj, 4),
                "lrt_p": round(float(chi2.sf(lrt_l_adj, df=1)), 5),
            },
        }

    # Bootstrap gap: Biopsy-Naive minus Prior-Biopsy for M0, M1, M2, M4_clean
    rng = np.random.default_rng(42)
    df_n = df[df["bio"] == 0.0].reset_index(drop=True)
    df_b = df[df["bio"] == 1.0].reset_index(drop=True)
    gap_models = ["M0", "M1", "M2", "M4_clean"]

    w_n, conc_n = _precompute_uno_matrices(
        df_n["os_days"].to_numpy(float), df_n["event"].to_numpy(float),
        {m: df_n[f"os_lp_{m}"].to_numpy(float) for m in gap_models},
    )
    w_b, conc_b = _precompute_uno_matrices(
        df_b["os_days"].to_numpy(float), df_b["event"].to_numpy(float),
        {m: df_b[f"os_lp_{m}"].to_numpy(float) for m in gap_models},
    )
    n_boot = 1000
    gap_os: dict[str, Any] = {}
    for m in gap_models:
        pt_n = float(np.sum(conc_n[m]) / np.sum(w_n))
        pt_b = float(np.sum(conc_b[m]) / np.sum(w_b))
        diffs = np.empty(n_boot)
        for k in range(n_boot):
            in_k = rng.integers(0, len(df_n), size=len(df_n))
            ib_k = rng.integers(0, len(df_b), size=len(df_b))
            un = float(np.sum(conc_n[m][np.ix_(in_k, in_k)]) / max(np.sum(w_n[np.ix_(in_k, in_k)]), 1e-12))
            ub = float(np.sum(conc_b[m][np.ix_(ib_k, ib_k)]) / max(np.sum(w_b[np.ix_(ib_k, ib_k)]), 1e-12))
            diffs[k] = un - ub
        lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
        p_two = 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0)))
        gap_os[m] = {
            "naive_uno_c": round(pt_n, 4),
            "prior_biopsy_uno_c": round(pt_b, 4),
            "delta_naive_minus_biopsy": round(pt_n - pt_b, 4),
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
            "p_boot_two_sided": round(min(1.0, p_two), 5),
        }

    # EOR-stratified biopsy breakdown for M0, M1, M2
    eor_strat: dict[str, Any] = {}
    for gval, glbl in ((1.0, "GTR"), (0.0, "Non_GTR")):
        eor_strat[glbl] = {}
        for bval, blbl in ((0.0, "Biopsy_Naive"), (1.0, "Prior_Biopsy")):
            sub = df[(df["eor_gtr"] == gval) & (df["bio"] == bval)].reset_index(drop=True)
            sub12 = sub[sub["mortality_12m"].notna()].reset_index(drop=True)
            t, e = sub["os_days"].to_numpy(float), sub["event"].to_numpy(float)
            y12 = sub12["mortality_12m"].to_numpy(int)
            entry = {
                "n_os": int(len(sub)),
                "events_os": int(e.sum()),
                "n_12m": int(len(sub12)),
                "deaths_12m": int(y12.sum()),
                "models": {},
            }
            for m in ("M0", "M1", "M2"):
                uc = uno_ipcw_c_index(t, e, t, e, sub[f"os_lp_{m}"].to_numpy(float)) if int(e.sum()) >= 3 else float("nan")
                auc = float(roc_auc_score(y12, sub12[f"m12_prob_{m}"].to_numpy(float))) if len(np.unique(y12)) == 2 else float("nan")
                entry["models"][m] = {
                    "uno_c": round(uc, 4) if np.isfinite(uc) else None,
                    "auroc_12m": round(auc, 4) if np.isfinite(auc) else None,
                }
            eor_strat[glbl][blbl] = entry

    print(f"  [A1] Cox M2 interaction: unadj={cox_out['M2']['unadjusted']['coef_interaction']} (p={cox_out['M2']['unadjusted']['wald_p']}), "
          f"age+EOR adj={cox_out['M2']['age_eor_adjusted']['coef_interaction']} (Wald p={cox_out['M2']['age_eor_adjusted']['wald_p']}, LRT p={cox_out['M2']['age_eor_adjusted']['lrt_p']})")
    print(f"  [A1] Logit M2 interaction: unadj={logit_out['M2']['unadjusted']['coef_interaction']} (p={logit_out['M2']['unadjusted']['wald_p']}), "
          f"age+EOR adj={logit_out['M2']['age_eor_adjusted']['coef_interaction']} (Wald p={logit_out['M2']['age_eor_adjusted']['wald_p']}, LRT p={logit_out['M2']['age_eor_adjusted']['lrt_p']})")

    return {
        "n_os": 355,
        "n_12m": 283,
        "cox_os_interaction": cox_out,
        "logit_12m_interaction": logit_out,
        "naive_minus_prior_biopsy_os_gap": gap_os,
        "eor_x_biopsy_stratification": eor_strat,
    }


# ---------------------------------------------------------------------------
# A2: Censored (<365d) vs. Included UCSF Comparison + IPCW 12m Sensitivity
# ---------------------------------------------------------------------------

def run_a2_censoring_and_ipcw(df_uc: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    print("\n=== Running A2: Censored (<365d) Comparison + IPCW 12-Month Audit ===", flush=True)
    inc = df_uc[df_uc["mortality_12m"].notna()].reset_index(drop=True)
    exc = df_uc[df_uc["mortality_12m"].isna()].reset_index(drop=True)
    assert len(inc) == 283 and len(exc) == 72

    # Verify raw pre-imaging count from clinical table too
    uc_clin_raw = pd.read_parquet(UPSTREAM_PROC / "ucsf_clinical_clean.parquet")
    n_pre_imaging_total = int(len(uc_clin_raw))
    n_pre_imaging_cens = int(uc_clin_raw["mortality_12m"].isna().sum())

    rows: list[dict[str, Any]] = []

    def _add_cont(label: str, col: str, decimals: int = 1) -> None:
        a = inc[col].dropna().to_numpy(float)
        b = exc[col].dropna().to_numpy(float)
        p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
        fmt = f"{{:.{decimals}f}}"
        rows.append({
            "Characteristic": label,
            "Included_Known_12m (N=283)": f"{fmt.format(np.median(a))} [{fmt.format(np.percentile(a, 25))}-{fmt.format(np.percentile(a, 75))}]",
            "Excluded_Censored_lt365d (N=72)": f"{fmt.format(np.median(b))} [{fmt.format(np.percentile(b, 25))}-{fmt.format(np.percentile(b, 75))}]",
            "P_Value": round(p, 5),
        })

    def _add_cat(label: str, s_inc: pd.Series, s_exc: pd.Series) -> None:
        a_n = int(s_inc.notna().sum())
        b_n = int(s_exc.notna().sum())
        a_pos = int((s_inc == 1).sum())
        b_pos = int((s_exc == 1).sum())
        _, p = fisher_exact([[a_pos, a_n - a_pos], [b_pos, b_n - b_pos]])
        rows.append({
            "Characteristic": label,
            "Included_Known_12m (N=283)": f"{a_pos}/{a_n} ({100.0 * a_pos / a_n:.1f}%)",
            "Excluded_Censored_lt365d (N=72)": f"{b_pos}/{b_n} ({100.0 * b_pos / b_n:.1f}%)",
            "P_Value": round(float(p), 5),
        })

    _add_cont("Age at MRI (years), median [IQR]", "age", 1)
    _add_cat("Sex: Male, n/N (%)", inc["sex_male"], exc["sex_male"])
    _add_cat("EOR: GTR, n/N (%)", inc["eor_gtr"], exc["eor_gtr"])
    _add_cat(
        "MGMT Methylated, n/N known (%)",
        inc["mgmt_status"].map({"methylated": 1, "unmethylated": 0}),
        exc["mgmt_status"].map({"methylated": 1, "unmethylated": 0}),
    )
    _add_cat(
        "Prior Stereotactic Biopsy, n/N (%)",
        (inc["biopsy_prior_to_imaging"] == "Yes").astype(int),
        (exc["biopsy_prior_to_imaging"] == "Yes").astype(int),
    )
    _add_cont("NCR Volume (mm^3), median [IQR]", "NCR_vol_mm3", 0)
    _add_cont("ED Volume (mm^3), median [IQR]", "ED_vol_mm3", 0)
    _add_cont("ET Volume (mm^3), median [IQR]", "ET_vol_mm3", 0)
    _add_cont("ED / ET Volume Ratio, median [IQR]", "ED_to_ET_ratio", 2)
    _add_cont("Whole-ED MD (10^-3 mm^2/s), median [IQR]", "audit_raw__MD_ED_whole_median", 3)
    _add_cont("Whole-ED FA, median [IQR]", "audit_raw__FA_ED_whole_median", 3)
    _add_cont("Observed Follow-up / OS Time (days), median [IQR]", "os_days", 1)

    comp_df = pd.DataFrame(rows)

    # Apply locked 12m models (read-only .predict_proba) to ALL 355 UCSF patients
    models_12m = ["M0", "M1", "M2", "M3", "M3_clean_ridge", "M4", "M4_clean"]
    probs_all: dict[str, np.ndarray] = {}
    for m in models_12m:
        pipe = joblib.load(UPSTREAM_FREEZE / f"frozen_12m_{m}.joblib")
        assert_pipeline_only(pipe)
        probs_all[m] = pipe.predict_proba(df_uc)[:, 1]

    ipcw_strata: dict[str, Any] = {}
    contrasts = [("M2", "M0"), ("M2", "M1"), ("M3", "M0"), ("M3", "M2"), ("M3_clean_ridge", "M0"), ("M3_clean_ridge", "M2")]

    for sname, mask in (
        ("All_UCSF", np.ones(len(df_uc), dtype=bool)),
        ("Biopsy_Naive", (df_uc["biopsy_prior_to_imaging"] == "No").to_numpy()),
        ("Prior_Biopsy", (df_uc["biopsy_prior_to_imaging"] == "Yes").to_numpy()),
    ):
        t = df_uc.loc[mask, "os_days"].to_numpy(float)
        e = df_uc.loc[mask, "event"].to_numpy(float)
        n_sub = int(mask.sum())
        n_cens_lt365 = int(((t < 365.0) & (e == 0.0)).sum())
        n_dead_le365 = int(((t <= 365.0) & (e == 1.0)).sum())
        n_alive_gt365 = int((t > 365.0).sum())

        rng = np.random.default_rng(42)
        n_boot = 1000
        boot_auc = {m: np.empty(n_boot) for m in models_12m}
        boot_bri = {m: np.empty(n_boot) for m in models_12m}
        pt_auc = {}
        pt_bri = {}
        for m in models_12m:
            pm = probs_all[m][mask]
            pt_auc[m] = ipcw_td_auroc(t, e, t, e, pm, t_eval=365.0)
            pt_bri[m] = _ipcw_brier_at_t(t, e, pm, t_eval=365.0)

        for b in range(n_boot):
            idx = rng.integers(0, n_sub, size=n_sub)
            tb, eb = t[idx], e[idx]
            for m in models_12m:
                pmb = probs_all[m][mask][idx]
                boot_auc[m][b] = ipcw_td_auroc(tb, eb, tb, eb, pmb, t_eval=365.0)
                boot_bri[m][b] = _ipcw_brier_at_t(tb, eb, pmb, t_eval=365.0)

        m_out = {}
        for m in models_12m:
            lo_a, hi_a = np.nanpercentile(boot_auc[m], [2.5, 97.5])
            lo_b, hi_b = np.nanpercentile(boot_bri[m], [2.5, 97.5])
            m_out[m] = {
                "ipcw_auroc_12m": round(float(pt_auc[m]), 4),
                "auroc_ci_low": round(float(lo_a), 4),
                "auroc_ci_high": round(float(hi_a), 4),
                "ipcw_brier_12m": round(float(pt_bri[m]), 4),
                "brier_ci_low": round(float(lo_b), 4),
                "brier_ci_high": round(float(hi_b), 4),
            }

        con_out = {}
        for a, b_mod in contrasts:
            diff = boot_auc[a] - boot_auc[b_mod]
            diff = diff[np.isfinite(diff)]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p_two = 2.0 * min(float(np.mean(diff <= 0.0)), float(np.mean(diff >= 0.0)))
            con_out[f"{a}_minus_{b_mod}"] = {
                "delta_ipcw_auroc": round(float(pt_auc[a] - pt_auc[b_mod]), 4),
                "ci_low": round(float(lo), 4),
                "ci_high": round(float(hi), 4),
                "p_boot_two_sided": round(min(1.0, p_two), 5),
            }

        ipcw_strata[sname] = {
            "n_total": n_sub,
            "n_deaths_le_365d": n_dead_le365,
            "n_alive_gt_365d": n_alive_gt365,
            "n_censored_lt_365d": n_cens_lt365,
            "models": m_out,
            "contrasts": con_out,
        }

    print(f"  [A2] Biopsy-Naive IPCW 12m AUROC (N=307): M0={ipcw_strata['Biopsy_Naive']['models']['M0']['ipcw_auroc_12m']}, "
          f"M1={ipcw_strata['Biopsy_Naive']['models']['M1']['ipcw_auroc_12m']}, "
          f"M2={ipcw_strata['Biopsy_Naive']['models']['M2']['ipcw_auroc_12m']}, "
          f"M3={ipcw_strata['Biopsy_Naive']['models']['M3']['ipcw_auroc_12m']}")

    return {
        "pre_imaging_valid_os_n": n_pre_imaging_total,
        "pre_imaging_censored_lt365d_n": n_pre_imaging_cens,
        "extracted_total_n": 355,
        "extracted_included_known_12m_n": 283,
        "extracted_excluded_censored_lt365d_n": 72,
        "baseline_comparison": rows,
        "ipcw_12m_sensitivity": ipcw_strata,
    }, comp_df


# ---------------------------------------------------------------------------
# A3: DCA Bootstrap 95% CIs + Control 1 Patient-Level Bootstrap
# ---------------------------------------------------------------------------

def _vec_ks_wass_no_nan(u_mat: np.ndarray, v_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized 2-sample KS and standardized Wasserstein-1 for NaN-free matrices."""
    n1, f = u_mat.shape
    n2 = v_mat.shape[0]
    z = np.vstack([u_mat, v_mat])  # (n1+n2, f)
    w = np.empty((n1 + n2, 1), dtype=np.float64)
    w[:n1, 0] = 1.0 / n1
    w[n1:, 0] = -1.0 / n2

    order = np.argsort(z, axis=0, kind="mergesort")
    z_s = np.take_along_axis(z, order, axis=0)
    w_s = np.take_along_axis(np.broadcast_to(w, z.shape), order, axis=0)
    cdf_diff = np.cumsum(w_s, axis=0)[:-1, :]
    dz = np.diff(z_s, axis=0)

    ks = np.max(np.where(dz > 0.0, np.abs(cdf_diff), 0.0), axis=0)
    w1 = np.sum(np.abs(cdf_diff) * dz, axis=0)
    sd_pool = np.sqrt(0.5 * (np.var(u_mat, axis=0, ddof=1) + np.var(v_mat, axis=0, ddof=1)))
    valid = sd_pool > 1e-12
    w_std = np.full(f, np.nan, dtype=np.float64)
    w_std[valid] = w1[valid] / sd_pool[valid]
    ks_out = np.where(valid, ks, np.nan)
    return ks_out, w_std


def _nan_safe_ks_wass(u_mat: np.ndarray, v_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise NaN-safe exact KS and standardized Wasserstein-1 (for small families with NaNs)."""
    f = u_mat.shape[1]
    ks = np.full(f, np.nan)
    ws = np.full(f, np.nan)
    for j in range(f):
        u = u_mat[:, j]
        v = v_mat[:, j]
        u = u[np.isfinite(u)]
        v = v[np.isfinite(v)]
        if len(u) < 10 or len(v) < 10:
            continue
        sd_pool = float(np.sqrt(0.5 * (np.var(u, ddof=1) + np.var(v, ddof=1))))
        if sd_pool <= 1e-12:
            continue
        ks[j] = float(ks_2samp(u, v).statistic)
        ws[j] = float(wasserstein_distance(u, v) / sd_pool)
    return ks, ws


# Global worker state for Control 1 patient-level bootstrap
_C1_DATA: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {}


def _c1_boot_worker(args: tuple[np.ndarray, np.ndarray]) -> dict[str, tuple[float, float]]:
    iu, iv = args
    res: dict[str, tuple[float, float]] = {}
    for fname, (um, vm, has_nan) in _C1_DATA.items():
        if has_nan:
            ks, ws = _nan_safe_ks_wass(um[iu], vm[iv])
        else:
            ks, ws = _vec_ks_wass_no_nan(um[iu], vm[iv])
        res[fname] = (float(np.nanmedian(ks)), float(np.nanmedian(ws)))
    return res


def run_a3_dca_ci_and_control1_boot(df_up: pd.DataFrame, df_uc: pd.DataFrame) -> dict[str, Any]:
    print("\n=== Running A3: DCA Bootstrap 95% CIs + Control 1 Patient-Level Bootstrap ===", flush=True)
    preds = pd.read_parquet(UPSTREAM_P3B / "ucsf_locked_predictions.parquet")
    df = preds.merge(df_uc[["patient_id", "eor_gtr"]], on="patient_id", how="inner")
    df12 = df[df["mortality_12m"].notna()].reset_index(drop=True)

    dca_models = ["M0", "M1", "M2", "M3", "M3_clean_ridge", "M4_clean"]
    dca_contrasts = [("M2", "M0"), ("M2", "M1"), ("M1", "M0")]
    thresholds = np.round(np.arange(0.15, 0.61, 0.05), 2)
    n_boot = 1000

    def _mean_nb(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float]:
        d = decision_curve_net_benefit(yt, yp, thresholds)
        return float(np.mean([x["net_benefit"] for x in d])), float(np.mean([x["treat_all"] for x in d]))

    dca_out: dict[str, Any] = {}
    strata_masks = {
        "Biopsy_Naive_All": (df12["biopsy_prior_to_imaging"] == "No").to_numpy(),
        "Biopsy_Naive_GTR": ((df12["biopsy_prior_to_imaging"] == "No") & (df12["eor_gtr"] == 1.0)).to_numpy(),
        "Biopsy_Naive_Non_GTR": ((df12["biopsy_prior_to_imaging"] == "No") & (df12["eor_gtr"] == 0.0)).to_numpy(),
        "All_UCSF": np.ones(len(df12), dtype=bool),
    }

    for sname, mask in strata_masks.items():
        sub = df12.loc[mask].reset_index(drop=True)
        yt = sub["mortality_12m"].to_numpy(int)
        n_s = len(yt)
        rng = np.random.default_rng(42)

        pt_nb = {}
        _, pt_all = _mean_nb(yt, sub["m12_prob_M0"].to_numpy(float))
        for m in dca_models:
            pt_nb[m], _ = _mean_nb(yt, sub[f"m12_prob_{m}"].to_numpy(float))

        boot_nb = {m: np.empty(n_boot) for m in dca_models}
        boot_all = np.empty(n_boot)
        probs_arr = {m: sub[f"m12_prob_{m}"].to_numpy(float) for m in dca_models}

        for b in range(n_boot):
            idx = rng.integers(0, n_s, size=n_s)
            yb = yt[idx]
            _, boot_all[b] = _mean_nb(yb, probs_arr["M0"][idx])
            for m in dca_models:
                boot_nb[m][b], _ = _mean_nb(yb, probs_arr[m][idx])

        m_res = {}
        for m in dca_models:
            lo, hi = np.percentile(boot_nb[m], [2.5, 97.5])
            m_res[m] = {"mean_nb": round(pt_nb[m], 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}
        lo_a, hi_a = np.percentile(boot_all, [2.5, 97.5])
        m_res["Treat_All"] = {"mean_nb": round(pt_all, 4), "ci_low": round(float(lo_a), 4), "ci_high": round(float(hi_a), 4)}

        c_res = {}
        for a, b_mod in dca_contrasts:
            diff = boot_nb[a] - boot_nb[b_mod]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p_two = 2.0 * min(float(np.mean(diff <= 0.0)), float(np.mean(diff >= 0.0)))
            c_res[f"{a}_minus_{b_mod}"] = {
                "delta_nb": round(pt_nb[a] - pt_nb[b_mod], 4),
                "ci_low": round(float(lo), 4),
                "ci_high": round(float(hi), 4),
                "p_boot_two_sided": round(min(1.0, p_two), 5),
            }

        dca_out[sname] = {"n_12m": int(n_s), "deaths_12m": int(yt.sum()), "models": m_res, "contrasts": c_res}

    print(f"  [A3] DCA Biopsy-Naive GTR M2-M1={dca_out['Biopsy_Naive_GTR']['contrasts']['M2_minus_M1']} | "
          f"M2-M0={dca_out['Biopsy_Naive_GTR']['contrasts']['M2_minus_M0']}")

    # Control 1 patient-level bootstrap (UPenn N=430 vs Biopsy-Naive UCSF N=307)
    df_uc_n = df_uc[df_uc["biopsy_prior_to_imaging"] == "No"].reset_index(drop=True)
    raw_dti = [f"audit_raw__{mod}_{s}_median" for mod in ("MD", "FA") for s in ("S1", "S2", "S3", "S4")]
    dti_ibsi = [c for c in df_up.columns if c.startswith(("FA_ED__", "FA_TC__", "MD_ED__", "MD_TC__", "AD_ED__", "AD_TC__", "RD_ED__", "RD_TC__"))]
    mri_ibsi = [c for c in df_up.columns if c.startswith(("T1_ED__", "T1_TC__", "T1ce_ED__", "T1ce_TC__", "T2_ED__", "T2_TC__", "FLAIR_ED__", "FLAIR_TC__"))]
    disc_feats = (
        [f"{p}_{s}_{m}" for p in PRIMARY_PAIRS for s in ("S1", "S2", "S3", "S4") for m in ("rho", "nmi")]
        + [f"{p}_{m}_theilsen_slope" for p in PRIMARY_PAIRS for m in ("rho", "nmi")]
    )
    fams = {
        "1_raw_shell_dti_medians": raw_dti,
        "2_dti_ibsi_radiomics": dti_ibsi,
        "3_structural_mri_ibsi": mri_ibsi,
        "4_radial_discordance": disc_feats,
    }

    _C1_DATA.clear()
    pt_c1: dict[str, dict[str, Any]] = {}
    for fname, cols in fams.items():
        um = df_up[cols].to_numpy(dtype=np.float64)
        vm = df_uc_n[cols].to_numpy(dtype=np.float64)
        has_nan = bool(np.isnan(um).any() or np.isnan(vm).any())
        _C1_DATA[fname] = (um, vm, has_nan)
        ks, ws = _nan_safe_ks_wass(um, vm) if has_nan else _vec_ks_wass_no_nan(um, vm)
        pt_c1[fname] = {
            "n_features": int(np.sum(np.isfinite(ks))),
            "ks_median": round(float(np.nanmedian(ks)), 4),
            "wass_std_median": round(float(np.nanmedian(ws)), 4),
        }

    # Verify exact parity with Table 3 SSOT!
    assert abs(pt_c1["1_raw_shell_dti_medians"]["ks_median"] - 0.2960) < 1e-4, pt_c1
    assert abs(pt_c1["2_dti_ibsi_radiomics"]["ks_median"] - 0.1942) < 1e-4, pt_c1
    assert abs(pt_c1["3_structural_mri_ibsi"]["ks_median"] - 0.2665) < 1e-4, pt_c1
    assert abs(pt_c1["4_radial_discordance"]["ks_median"] - 0.1443) < 1e-4, pt_c1
    print("  [A3] Control 1 vectorized parity check PASSED (exact 4-decimal match with Table 3)!", flush=True)

    n_boot_c1 = 500
    rng_c1 = np.random.default_rng(42)
    boot_jobs = [
        (rng_c1.integers(0, len(df_up), size=len(df_up)), rng_c1.integers(0, len(df_uc_n), size=len(df_uc_n)))
        for _ in range(n_boot_c1)
    ]
    t_c1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=8) as ex:
        boot_res = list(ex.map(_c1_boot_worker, boot_jobs))
    c1_sec = round(time.perf_counter() - t_c1, 2)

    fam_boot_ks = {f: np.array([r[f][0] for r in boot_res]) for f in fams}
    fam_boot_ws = {f: np.array([r[f][1] for r in boot_res]) for f in fams}

    c1_families: dict[str, Any] = {}
    for f in fams:
        lo_k, hi_k = np.nanpercentile(fam_boot_ks[f], [2.5, 97.5])
        lo_w, hi_w = np.nanpercentile(fam_boot_ws[f], [2.5, 97.5])
        c1_families[f] = {
            **pt_c1[f],
            "ks_patient_boot_ci_low": round(float(lo_k), 4),
            "ks_patient_boot_ci_high": round(float(hi_k), 4),
            "wass_patient_boot_ci_low": round(float(lo_w), 4),
            "wass_patient_boot_ci_high": round(float(hi_w), 4),
        }

    c1_pairs = [
        ("4_radial_discordance", "1_raw_shell_dti_medians"),
        ("4_radial_discordance", "2_dti_ibsi_radiomics"),
        ("4_radial_discordance", "3_structural_mri_ibsi"),
        ("2_dti_ibsi_radiomics", "3_structural_mri_ibsi"),
    ]
    c1_contrasts: dict[str, Any] = {}
    for a, b_fam in c1_pairs:
        dk = fam_boot_ks[a] - fam_boot_ks[b_fam]
        dw = fam_boot_ws[a] - fam_boot_ws[b_fam]
        lo_k, hi_k = np.nanpercentile(dk, [2.5, 97.5])
        lo_w, hi_w = np.nanpercentile(dw, [2.5, 97.5])
        pk = 2.0 * min(float(np.mean(dk <= 0.0)), float(np.mean(dk >= 0.0)))
        pw = 2.0 * min(float(np.mean(dw <= 0.0)), float(np.mean(dw >= 0.0)))
        c1_contrasts[f"{a}_minus_{b_fam}"] = {
            "delta_ks_median": round(pt_c1[a]["ks_median"] - pt_c1[b_fam]["ks_median"], 4),
            "ks_ci_low": round(float(lo_k), 4),
            "ks_ci_high": round(float(hi_k), 4),
            "ks_patient_boot_p": round(min(1.0, pk), 5),
            "delta_wass_median": round(pt_c1[a]["wass_std_median"] - pt_c1[b_fam]["wass_std_median"], 4),
            "wass_ci_low": round(float(lo_w), 4),
            "wass_ci_high": round(float(hi_w), 4),
            "wass_patient_boot_p": round(min(1.0, pw), 5),
        }

    print(f"  [A3] Control 1 patient-level bootstrap (B={n_boot_c1}) done in {c1_sec}s:")
    for k, v in c1_contrasts.items():
        print(f"       {k}: dKS={v['delta_ks_median']} [{v['ks_ci_low']}, {v['ks_ci_high']}] p={v['ks_patient_boot_p']} | "
              f"dW={v['delta_wass_median']} [{v['wass_ci_low']}, {v['wass_ci_high']}] p={v['wass_patient_boot_p']}")

    return {
        "dca_bootstrap_1000x": dca_out,
        "control1_patient_level_bootstrap": {
            "n_boot": n_boot_c1,
            "n_upenn": int(len(df_up)),
            "n_ucsf_biopsy_naive": int(len(df_uc_n)),
            "wall_clock_sec": c1_sec,
            "families": c1_families,
            "contrasts": c1_contrasts,
        },
    }


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_up, df_uc = _load_cohorts()

    a1 = run_a1_biopsy_casemix(df_uc)
    (OUT_DIR / "a1_biopsy_casemix_adjusted.json").write_text(json.dumps(a1, indent=2), encoding="utf-8")

    a2, comp_df = run_a2_censoring_and_ipcw(df_uc)
    (OUT_DIR / "a2_censoring_and_ipcw.json").write_text(json.dumps(a2, indent=2), encoding="utf-8")
    comp_df.to_csv(OUT_DIR / "censoring_comparison.csv", index=False)

    a3 = run_a3_dca_ci_and_control1_boot(df_up, df_uc)
    (OUT_DIR / "a3_dca_ci_and_control1_boot.json").write_text(json.dumps(a3, indent=2), encoding="utf-8")

    elapsed = round(time.perf_counter() - t_all, 2)
    print(f"\nRound 1 A1-A3 sensitivity analyses complete in {elapsed}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
