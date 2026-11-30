"""Phase 3B: Single-Shot LOCKED External Validation on UCSF-PDGM (N_OS=355, N_12m=283).

STRICT ANTI-LEAKAGE: Never fits any imputer, scaler, selector, threshold, Cox baseline
hazard, or ComBat transform on UCSF-PDGM. Strictly .predict() / .predict_proba() /
.transform() using frozen UPenn-GBM pipelines from Phase 3A.

Run (ONLY AFTER phase3a_supplement_freeze.py completes):
    uv run python projects/p01_gbm_peritumoral/src/phase3b_locked_ucsf_validation.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines import CoxPHFitter
from lifelines.statistics import multivariate_logrank_test
from scipy.stats import ks_2samp, mannwhitneyu, norm, theilslopes, wasserstein_distance
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from core.leakage_guard import (  # noqa: E402
    assert_patient_disjoint,
    assert_pipeline_only,
    audit_auc_suspicion,
)
from core.radial_discordance import DISCORDANCE_PAIRS, SHELL_SPECS  # noqa: E402
from core.survival_metrics import (  # noqa: E402
    CensoringKM,
    binary_classification_metrics,
    decision_curve_net_benefit,
    harrell_c_index,
    integrated_brier_score,
    ipcw_td_auroc,
    uno_ipcw_c_index,
)

P01 = REPO / "projects/p01_gbm_peritumoral"
PROC = P01 / "data/processed"
FREEZE_DIR = P01 / "outputs/frozen_models_p3a"
OUT_DIR = P01 / "outputs/phase3b_results"
REPORTS = P01 / "reports"

IBS_EVAL_TIMES = np.linspace(30.0, 730.0, 24)
PRIMARY_PAIRS = ("FLAIR_MD", "FLAIR_FA", "T2_MD", "T2_FA")

MODEL_NAMES_OS = [
    "M0", "M1", "M2", "M3", "M4",
    "M3_clean_ridge", "M4_clean",
    "M1_TC", "M1_ED", "M2_TC", "M2_ED",
]
MODEL_NAMES_12M = [
    "M0", "M1", "M2", "M3", "M4",
    "M3_clean_ridge", "M3_clean_xgb", "M4_clean",
    "M1_TC", "M1_ED", "M2_TC", "M2_ED",
]


# ---------------------------------------------------------------------------
# Fast Vectorized Bootstrap Uno C-index & Exact Two-Sided DeLong Test
# ---------------------------------------------------------------------------

def _precompute_uno_matrices(
    times: np.ndarray, events: np.ndarray, risks_dict: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Precompute pairwise weight, comparability, and concordance matrices."""
    n = len(times)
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
    return w, comp.astype(np.float64), conc_mats


def _bootstrap_uno_ci_and_contrasts(
    times: np.ndarray,
    events: np.ndarray,
    risks_dict: dict[str, np.ndarray],
    contrasts: list[tuple[str, str]],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """1000-bootstrap Uno C-index 95% CIs and paired contrast CIs + two-sided p."""
    w, _, conc_mats = _precompute_uno_matrices(times, events, risks_dict)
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
            num_b = float(np.sum(conc_mats[m][np.ix_(idx, idx)]))
            boot_vals[m][b] = num_b / den_b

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
    """Sun & Xu (2014) fast DeLong AUC vector & covariance matrix for k models."""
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
        z = diff / np.sqrt(max(var_d, 1e-12))
        p_val = float(2.0 * norm.sf(abs(z)))
        con_out[f"{a}_minus_{b_mod}"] = {
            "delta_auroc": round(diff, 4),
            "delong_p": round(p_val, 5),
        }
    return ci_out, con_out


# ---------------------------------------------------------------------------
# Data & Model Loading
# ---------------------------------------------------------------------------

def _load_cohorts() -> tuple[pd.DataFrame, pd.DataFrame]:
    def _prep(prefix: str) -> pd.DataFrame:
        clin = pd.read_parquet(PROC / f"{prefix}_clinical_clean.parquet")
        disc = pd.read_parquet(PROC / f"{prefix}_l1h1_discordance.parquet").drop(
            columns=["cohort", "mask_source"], errors="ignore"
        )
        rad = pd.read_parquet(PROC / f"{prefix}_m1_m2_ibsi_radiomics.parquet").drop(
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


def _load_frozen_models() -> tuple[dict[str, Any], dict[str, Any]]:
    os_models, bin_models = {}, {}
    for m in MODEL_NAMES_OS:
        p = joblib.load(FREEZE_DIR / f"frozen_os_{m}.joblib")
        assert_pipeline_only(p)
        os_models[m] = p
    for m in MODEL_NAMES_12M:
        p = joblib.load(FREEZE_DIR / f"frozen_12m_{m}.joblib")
        assert_pipeline_only(p)
        bin_models[m] = p
    return os_models, bin_models


# ---------------------------------------------------------------------------
# Stratum Evaluation
# ---------------------------------------------------------------------------

def _evaluate_stratum(
    name: str,
    df_uc_os: pd.DataFrame,
    df_up_os: pd.DataFrame,
    os_models: dict[str, Any],
    bin_models: dict[str, Any],
    alerts: list[str],
) -> tuple[dict[str, Any], pd.DataFrame]:
    times = df_uc_os["os_days"].to_numpy(dtype=np.float64)
    events = df_uc_os["event"].to_numpy(dtype=np.float64)

    risks = {m: pipe.predict(df_uc_os) for m, pipe in os_models.items()}
    os_contrasts = [
        ("M3", "M0"), ("M3", "M2"), ("M3_clean_ridge", "M0"), ("M3_clean_ridge", "M2"),
        ("M4", "M0"), ("M4", "M2"), ("M4_clean", "M0"), ("M4_clean", "M2"),
        ("M1", "M0"), ("M2", "M1"), ("M2_ED", "M1_ED"), ("M2_TC", "M1_TC"),
    ]
    uno_cis, os_con = _bootstrap_uno_ci_and_contrasts(times, events, risks, os_contrasts, n_boot=1000, seed=42)

    os_metrics: dict[str, Any] = {}
    for m, pipe in os_models.items():
        r = risks[m]
        h_c = harrell_c_index(times, events, r)
        td_auc = ipcw_td_auroc(times, events, times, events, r, 365.0)
        surv = pipe.named_steps["model"].predict_survival_function(
            pipe.named_steps["prep"].transform(df_uc_os), IBS_EVAL_TIMES
        )
        ibs = integrated_brier_score(times, events, times, events, surv, IBS_EVAL_TIMES)

        # Cox external calibration slope
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c_cal = CoxPHFitter(penalizer=1e-4).fit(
                pd.DataFrame({"lp": r, "T": times, "E": events}), "T", "E", show_progress=False
            )
        cal_slope = float(c_cal.params_["lp"])

        # KM risk-tertile log-rank using UPenn training cutoffs ONLY
        lp_up = pipe.predict(df_up_os)
        cuts = np.percentile(lp_up, [33.3333, 66.6667])
        grp = np.digitize(r, cuts)
        lr_res = multivariate_logrank_test(times, grp, events)

        for lbl, val in (("uno_c", uno_cis[m]["uno_c"]), ("td_auc", td_auc)):
            al = audit_auc_suspicion(val, f"{name}_OS_{m}_{lbl}")
            if al != "OK":
                alerts.append(al)

        os_metrics[m] = {
            **uno_cis[m],
            "harrell_c": round(h_c, 4),
            "td_auroc_12m": round(td_auc, 4),
            "ibs_24m": round(ibs, 4),
            "cox_calib_slope": round(cal_slope, 4),
            "km_tertile_logrank_p": float(lr_res.p_value),
        }

    # 12m Binary OS
    df_12m = df_uc_os[df_uc_os["mortality_12m"].notna()].reset_index(drop=True)
    y_12m = df_12m["mortality_12m"].to_numpy(dtype=int)
    probs = {m: pipe.predict_proba(df_12m)[:, 1] for m, pipe in bin_models.items()}

    bin_contrasts = [
        ("M3", "M0"), ("M3", "M2"),
        ("M3_clean_ridge", "M0"), ("M3_clean_ridge", "M2"),
        ("M3_clean_xgb", "M0"), ("M3_clean_xgb", "M2"),
        ("M4", "M0"), ("M4", "M2"), ("M4_clean", "M0"), ("M4_clean", "M2"),
        ("M1", "M0"), ("M2", "M1"), ("M2_ED", "M1_ED"), ("M2_TC", "M1_TC"),
    ]
    auc_cis, bin_con = _delong_auroc_ci_and_contrasts(y_12m, probs, bin_contrasts)

    bin_metrics: dict[str, Any] = {}
    for m in MODEL_NAMES_12M:
        bm = binary_classification_metrics(y_12m, probs[m])
        al = audit_auc_suspicion(bm["auroc"], f"{name}_12m_{m}_auroc")
        if al != "OK":
            alerts.append(al)

        dca_all = decision_curve_net_benefit(y_12m, probs[m])
        mean_nb = float(np.mean([d["net_benefit"] for d in dca_all]))
        mean_nb_all = float(np.mean([d["treat_all"] for d in dca_all]))

        dca_gtr = {}
        for gval, glbl in ((1.0, "GTR"), (0.0, "Non_GTR")):
            mask_g = (df_12m["eor_gtr"] == gval).to_numpy()
            if int(mask_g.sum()) >= 10:
                dg = decision_curve_net_benefit(y_12m[mask_g], probs[m][mask_g])
                dca_gtr[glbl] = round(float(np.mean([d["net_benefit"] for d in dg])), 4)

        bin_metrics[m] = {
            **auc_cis[m],
            "brier": round(bm["brier"], 4),
            "calib_intercept": round(bm["calib_intercept"], 4),
            "calib_slope": round(bm["calib_slope"], 4),
            "mean_dca_net_benefit_15_60": round(mean_nb, 4),
            "mean_dca_treat_all_15_60": round(mean_nb_all, 4),
            "mean_dca_by_eor": dca_gtr,
            "dca_curve": dca_all,
        }

    pred_df = df_uc_os[["patient_id", "biopsy_prior_to_imaging", "os_days", "event", "mortality_12m"]].copy()
    for m, r in risks.items():
        pred_df[f"os_lp_{m}"] = r
    for m, p in probs.items():
        s = pd.Series(np.nan, index=pred_df.index, dtype=float)
        s.loc[df_uc_os["mortality_12m"].notna().values] = p
        pred_df[f"m12_prob_{m}"] = s

    return {
        "n_os": int(len(df_uc_os)),
        "n_12m": int(len(df_12m)),
        "os_metrics": os_metrics,
        "os_contrasts": os_con,
        "bin_12m_metrics": bin_metrics,
        "bin_12m_contrasts": bin_con,
    }, pred_df


# ---------------------------------------------------------------------------
# Mechanistic Controls 1, 2, 3 & SHAP
# ---------------------------------------------------------------------------

def control1_bvalue_invariance(df_up: pd.DataFrame, df_uc_all: pd.DataFrame) -> dict[str, Any]:
    """KS & standardized Wasserstein-1 shift (UPenn b=1000 vs UCSF b=2000)."""
    df_uc_naive = df_uc_all[df_uc_all["biopsy_prior_to_imaging"] == "No"]

    raw_dti = [f"audit_raw__{mod}_{s}_median" for mod in ("MD", "FA") for s in ("S1", "S2", "S3", "S4")]
    dti_ibsi = [c for c in df_up.columns if c.startswith(("FA_ED__", "FA_TC__", "MD_ED__", "MD_TC__", "AD_ED__", "AD_TC__", "RD_ED__", "RD_TC__"))]
    mri_ibsi = [c for c in df_up.columns if c.startswith(("T1_ED__", "T1_TC__", "T1ce_ED__", "T1ce_TC__", "T2_ED__", "T2_TC__", "FLAIR_ED__", "FLAIR_TC__"))]
    disc_feats = (
        [f"{p}_{s}_{m}" for p in PRIMARY_PAIRS for s in ("S1", "S2", "S3", "S4") for m in ("rho", "nmi")]
        + [f"{p}_{m}_theilsen_slope" for p in PRIMARY_PAIRS for m in ("rho", "nmi")]
    )

    families = {
        "1_raw_shell_dti_medians": raw_dti,
        "2_dti_ibsi_radiomics": dti_ibsi,
        "3_structural_mri_ibsi": mri_ibsi,
        "4_radial_discordance": disc_feats,
    }

    def _run_shift(uc_sub: pd.DataFrame) -> dict[str, Any]:
        fam_stats: dict[str, Any] = {}
        raw_vectors: dict[str, dict[str, np.ndarray]] = {}
        for fname, cols in families.items():
            ks_list, was_list = [], []
            for c in cols:
                u = df_up[c].dropna().to_numpy(dtype=np.float64)
                v = uc_sub[c].dropna().to_numpy(dtype=np.float64)
                if len(u) < 10 or len(v) < 10:
                    continue
                sd_pool = float(np.sqrt(0.5 * (np.var(u, ddof=1) + np.var(v, ddof=1))))
                if sd_pool <= 1e-12:
                    continue
                ks_stat = float(ks_2samp(u, v).statistic)
                w_std = float(wasserstein_distance(u, v) / sd_pool)
                ks_list.append(ks_stat)
                was_list.append(w_std)
            ks_a, ws_a = np.asarray(ks_list), np.asarray(was_list)
            raw_vectors[fname] = {"ks": ks_a, "w": ws_a}
            fam_stats[fname] = {
                "n_features": len(ks_list),
                "ks_median": round(float(np.median(ks_a)), 4),
                "ks_iqr": [round(float(np.percentile(ks_a, 25)), 4), round(float(np.percentile(ks_a, 75)), 4)],
                "wass_std_median": round(float(np.median(ws_a)), 4),
                "wass_std_iqr": [round(float(np.percentile(ws_a, 25)), 4), round(float(np.percentile(ws_a, 75)), 4)],
            }
        # Mann-Whitney U tests: discordance vs raw DTI, and vs DTI IBSI
        tests = {}
        d_vec = raw_vectors["4_radial_discordance"]
        for ref in ("1_raw_shell_dti_medians", "2_dti_ibsi_radiomics"):
            tests[f"disc_lt_{ref}_ks_p"] = float(mannwhitneyu(d_vec["ks"], raw_vectors[ref]["ks"], alternative="less").pvalue)
            tests[f"disc_lt_{ref}_wass_p"] = float(mannwhitneyu(d_vec["w"], raw_vectors[ref]["w"], alternative="less").pvalue)
        return {"families": fam_stats, "mannwhitney_tests": tests}

    return {
        "upenn_vs_ucsf_biopsy_naive": _run_shift(df_uc_naive),
        "upenn_vs_ucsf_all": _run_shift(df_uc_all),
    }


def _recompute_permuted_discordance(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Permute valid shell labels (S1..S4) per patient and recompute radial gradients."""
    out = df.copy()
    mids = np.array([m for _, _, _, m in SHELL_SPECS], dtype=np.float64)
    s_names = [s for s, *_ in SHELL_SPECS]
    valid_mat = out[[f"{s}_valid" for s in s_names]].to_numpy(dtype=int)

    # Pre-generate one permutation of valid shell positions per patient
    perms = []
    for i in range(len(out)):
        v_idx = np.where(valid_mat[i] == 1)[0]
        p_idx = np.arange(4)
        if len(v_idx) >= 2:
            p_idx[v_idx] = rng.permutation(v_idx)
        perms.append(p_idx)
    perms_arr = np.vstack(perms)

    for m1, m2 in DISCORDANCE_PAIRS:
        pair = f"{m1}_{m2}"
        for metric in ("rho", "nmi"):
            cols = [f"{pair}_{s}_{metric}" for s in s_names]
            arr = out[cols].to_numpy(dtype=np.float64)
            perm_arr = np.take_along_axis(arr, perms_arr, axis=1)
            for j, c in enumerate(cols):
                out[c] = perm_arr[:, j]

            ols_v = np.full(len(out), np.nan)
            ts_v = np.full(len(out), np.nan)
            for i in range(len(out)):
                ok = np.isfinite(perm_arr[i])
                if np.sum(ok) >= 2:
                    xm, yv = mids[ok], perm_arr[i, ok]
                    ols_v[i] = float(np.polyfit(xm, yv, 1)[0])
                    ts_v[i] = float(theilslopes(yv, xm)[0])
            out[f"{pair}_{metric}_ols_slope"] = ols_v
            out[f"{pair}_{metric}_theilsen_slope"] = ts_v
            out[f"{pair}_{metric}_delta_S1_S3"] = perm_arr[:, 0] - perm_arr[:, 2]
            out[f"{pair}_{metric}_delta_S1_S4"] = perm_arr[:, 0] - perm_arr[:, 3]
    return out


def control2_shell_permutation(
    df_uc: pd.DataFrame,
    os_models: dict[str, Any],
    bin_models: dict[str, Any],
    n_perm: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Shell-order permutation negative control (100 permutations) on UCSF."""
    rng = np.random.default_rng(seed)
    models_check = ["M3", "M3_clean_ridge", "M4", "M4_clean"]

    times = df_uc["os_days"].to_numpy(dtype=np.float64)
    events = df_uc["event"].to_numpy(dtype=np.float64)
    m12_mask = df_uc["mortality_12m"].notna().to_numpy()
    y12 = df_uc.loc[m12_mask, "mortality_12m"].to_numpy(dtype=int)

    obs_uno = {m: uno_ipcw_c_index(times, events, times, events, os_models[m].predict(df_uc)) for m in models_check}
    obs_auc = {m: float(roc_auc_score(y12, bin_models[m].predict_proba(df_uc.loc[m12_mask])[:, 1])) for m in models_check}

    perm_uno = {m: np.empty(n_perm, dtype=np.float64) for m in models_check}
    perm_auc = {m: np.empty(n_perm, dtype=np.float64) for m in models_check}

    for p in range(n_perm):
        df_perm = _recompute_permuted_discordance(df_uc, rng)
        for m in models_check:
            perm_uno[m][p] = uno_ipcw_c_index(times, events, times, events, os_models[m].predict(df_perm))
            perm_auc[m][p] = float(roc_auc_score(y12, bin_models[m].predict_proba(df_perm.loc[m12_mask])[:, 1]))

    out = {}
    for m in models_check:
        pu, pa = perm_uno[m], perm_auc[m]
        out[m] = {
            "obs_uno_c": round(obs_uno[m], 4),
            "perm_uno_c_mean": round(float(np.mean(pu)), 4),
            "perm_uno_c_sd": round(float(np.std(pu, ddof=1)), 4),
            "delta_uno_c": round(obs_uno[m] - float(np.mean(pu)), 4),
            "perm_p_uno_c": round(float(np.mean(pu >= obs_uno[m])), 4),
            "obs_12m_auroc": round(obs_auc[m], 4),
            "perm_12m_auroc_mean": round(float(np.mean(pa)), 4),
            "perm_12m_auroc_sd": round(float(np.std(pa, ddof=1)), 4),
            "delta_12m_auroc": round(obs_auc[m] - float(np.mean(pa)), 4),
            "perm_p_12m_auroc": round(float(np.mean(pa >= obs_auc[m])), 4),
        }
    return out


def control3_mgmt_and_biopsy_interaction(
    df_uc: pd.DataFrame, os_models: dict[str, Any], bin_models: dict[str, Any]
) -> dict[str, Any]:
    """Post-hoc MGMT subgroup sensitivity & formal lp * prior_biopsy interaction."""
    mods = ["M0", "M1", "M2", "M3_clean_ridge", "M4_clean"]
    mgmt_out: dict[str, Any] = {}
    for status in ("methylated", "unmethylated"):
        sub = df_uc[df_uc["mgmt_status"] == status].reset_index(drop=True)
        t, e = sub["os_days"].to_numpy(dtype=np.float64), sub["event"].to_numpy(dtype=np.float64)
        sub12 = sub[sub["mortality_12m"].notna()].reset_index(drop=True)
        y12 = sub12["mortality_12m"].to_numpy(dtype=int)
        mgmt_out[status] = {"n_os": len(sub), "n_12m": len(sub12), "models": {}}
        for m in mods:
            u_c = uno_ipcw_c_index(t, e, t, e, os_models[m].predict(sub))
            auc = float(roc_auc_score(y12, bin_models[m].predict_proba(sub12)[:, 1]))
            mgmt_out[status]["models"][m] = {"uno_c": round(u_c, 4), "auroc_12m": round(auc, 4)}

    # Biopsy interaction in CoxPH
    inter_out: dict[str, Any] = {}
    bio_bin = (df_uc["biopsy_prior_to_imaging"] == "Yes").astype(np.float64).to_numpy()
    t_all = df_uc["os_days"].to_numpy(dtype=np.float64)
    e_all = df_uc["event"].to_numpy(dtype=np.float64)
    for m in ("M0", "M2", "M3_clean_ridge", "M4_clean"):
        lp = os_models[m].predict(df_uc)
        df_int = pd.DataFrame({"lp": lp, "bio": bio_bin, "lp_x_bio": lp * bio_bin, "T": t_all, "E": e_all})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cph = CoxPHFitter(penalizer=1e-4).fit(df_int, "T", "E", show_progress=False)
        inter_out[m] = {
            "coef_lp": round(float(cph.params_["lp"]), 4),
            "coef_bio": round(float(cph.params_["bio"]), 4),
            "coef_interaction": round(float(cph.params_["lp_x_bio"]), 4),
            "interaction_p": round(float(cph.summary.loc["lp_x_bio", "p"]), 5),
        }

    return {"mgmt_subgroups": mgmt_out, "biopsy_interaction": inter_out}


def compute_shap_tables(
    df_up: pd.DataFrame, df_uc: pd.DataFrame, os_models: dict[str, Any], bin_models: dict[str, Any]
) -> dict[str, Any]:
    """Compute SHAP on UCSF using UPenn training background only."""
    bg_up = df_up.sample(n=min(100, len(df_up)), random_state=42)
    df_uc_12m = df_uc[df_uc["mortality_12m"].notna()].reset_index(drop=True)
    shap_summary: dict[str, Any] = {}

    for m in ("M2", "M3_clean_ridge", "M4_clean"):
        # OS (linear Cox)
        p_os = os_models[m]
        names = p_os.named_steps["prep"].selected_feature_names_
        X_bg = p_os.named_steps["prep"].transform(bg_up)
        X_uc = p_os.named_steps["prep"].transform(df_uc)
        coefs = p_os.named_steps["model"].coef_
        # Exact linear SHAP: coef_j * (x_ij - E[x_bg_j])
        sv_os = (X_uc - np.mean(X_bg, axis=0, keepdims=True)) * coefs[None, :]
        df_sv = pd.DataFrame(sv_os, columns=names)
        df_sv.insert(0, "patient_id", df_uc["patient_id"].values)
        df_sv.to_parquet(OUT_DIR / f"shap_os_{m}.parquet", index=False)

        mean_abs = np.mean(np.abs(sv_os), axis=0)
        top8 = np.argsort(-mean_abs)[:8]
        shap_summary[f"os_{m}"] = [{"feature": names[i], "mean_abs_shap": round(float(mean_abs[i]), 5)} for i in top8]

        # 12m Binary
        p_12 = bin_models[m]
        names12 = p_12.named_steps["prep"].selected_feature_names_
        X_bg12 = p_12.named_steps["prep"].transform(bg_up)
        X_uc12 = p_12.named_steps["prep"].transform(df_uc_12m)
        est12 = p_12.named_steps["model"]
        if hasattr(est12, "coef_"):
            sv_12 = (X_uc12 - np.mean(X_bg12, axis=0, keepdims=True)) * est12.coef_[None, :]
        else:
            contribs = est12.model_.get_booster().predict(xgb.DMatrix(X_uc12), pred_contribs=True)
            sv_12 = contribs[:, :-1]
        df_sv12 = pd.DataFrame(sv_12, columns=names12)
        df_sv12.insert(0, "patient_id", df_uc_12m["patient_id"].values)
        df_sv12.to_parquet(OUT_DIR / f"shap_12m_{m}.parquet", index=False)

        mean_abs12 = np.mean(np.abs(sv_12), axis=0)
        top8_12 = np.argsort(-mean_abs12)[:8]
        shap_summary[f"12m_{m}"] = [{"feature": names12[i], "mean_abs_shap": round(float(mean_abs12[i]), 5)} for i in top8_12]

    return shap_summary


# ---------------------------------------------------------------------------
# Formal Pre-Registered Falsification Rule
# ---------------------------------------------------------------------------

def evaluate_falsification_verdict(
    strata_res: dict[str, Any], perm_res: dict[str, Any]
) -> dict[str, Any]:
    """Evaluate pre-registered SUPPORTED vs FALSIFIED rule."""
    candidates = ("M3", "M3_clean_ridge", "M4", "M4_clean")
    stratum_checks = {}
    any_candidate_passes_both = False

    for cand in candidates:
        passes_strata = True
        detail = {}
        for sname in ("All_UCSF", "Biopsy_Naive"):
            st = strata_res[sname]
            # Beats BOTH M0 and M2 significantly on OS (CI > 0) OR 12m (DeLong p < 0.05 & delta > 0)
            os_beat_m0 = st["os_contrasts"][f"{cand}_minus_M0"]["ci_low"] > 0.0
            os_beat_m2 = st["os_contrasts"][f"{cand}_minus_M2"]["ci_low"] > 0.0
            os_sig = os_beat_m0 and os_beat_m2

            b_m0 = st["bin_12m_contrasts"][f"{cand}_minus_M0"]
            b_m2 = st["bin_12m_contrasts"][f"{cand}_minus_M2"]
            b_sig = (b_m0["delta_auroc"] > 0 and b_m0["delong_p"] < 0.05) and (
                b_m2["delta_auroc"] > 0 and b_m2["delong_p"] < 0.05
            )

            dca_pos = st["bin_12m_metrics"][cand]["mean_dca_net_benefit_15_60"] > 0.0
            perm_collapse = perm_res[cand]["delta_uno_c"] > 0.0 and perm_res[cand]["perm_p_uno_c"] < 0.05
            passed = (os_sig or b_sig) and dca_pos and perm_collapse
            if not passed:
                passes_strata = False
            detail[sname] = {
                "os_sig_beats_M0_and_M2": os_sig,
                "bin12m_sig_beats_M0_and_M2": b_sig,
                "positive_dca_15_60": dca_pos,
                "perm_collapse": perm_collapse,
                "passed": passed,
            }
        stratum_checks[cand] = {"passes_both_All_and_BiopsyNaive": passes_strata, "strata": detail}
        if passes_strata:
            any_candidate_passes_both = True

    verdict = "SUPPORTED" if any_candidate_passes_both else "FALSIFIED"
    return {"verdict": verdict, "candidate_checks": stratum_checks}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    df_up, df_uc = _load_cohorts()
    os_models, bin_models = _load_frozen_models()
    alerts: list[str] = []

    strata_defs = {
        "All_UCSF": df_uc,
        "Biopsy_Naive": df_uc[df_uc["biopsy_prior_to_imaging"] == "No"].reset_index(drop=True),
        "Prior_Biopsy": df_uc[df_uc["biopsy_prior_to_imaging"] == "Yes"].reset_index(drop=True),
    }

    strata_res: dict[str, Any] = {}
    pred_all_df: pd.DataFrame | None = None
    for sname, sdf in strata_defs.items():
        res_s, pred_s = _evaluate_stratum(sname, sdf, df_up, os_models, bin_models, alerts)
        strata_res[sname] = res_s
        if sname == "All_UCSF":
            pred_all_df = pred_s

    assert pred_all_df is not None
    pred_all_df.to_parquet(OUT_DIR / "ucsf_locked_predictions.parquet", index=False)

    ctrl1 = control1_bvalue_invariance(df_up, df_uc)
    ctrl2 = control2_shell_permutation(df_uc, os_models, bin_models, n_perm=100, seed=42)
    ctrl3 = control3_mgmt_and_biopsy_interaction(df_uc, os_models, bin_models)
    shap_sum = compute_shap_tables(df_up, df_uc, os_models, bin_models)
    verdict = evaluate_falsification_verdict(strata_res, ctrl2)

    report = {
        "integrity": {
            "patient_disjoint": "PASSED",
            "zero_ucsf_fitting": True,
            "leakage_alerts": alerts,
            "n_upenn_train": int(len(df_up)),
            "n_ucsf_os": int(len(df_uc)),
            "n_ucsf_12m": int(df_uc["mortality_12m"].notna().sum()),
        },
        "strata_results": strata_res,
        "control1_bvalue_invariance": ctrl1,
        "control2_shell_permutation": ctrl2,
        "control3_mgmt_and_biopsy": ctrl3,
        "shap_top8": shap_sum,
        "falsification_verdict": verdict,
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
    }
    rep_path = REPORTS / "phase3b_ucsf_validation_report.json"
    rep_path.write_text(json.dumps(report, indent=2))

    # Print compact terminal summary
    print("=" * 98)
    print(f"PHASE 3B LOCKED UCSF-PDGM EXTERNAL VALIDATION | VERDICT: {verdict['verdict']} | Alerts={len(alerts)} | {report['wall_clock_sec']}s")
    print("=" * 98)
    for sname in ("All_UCSF", "Biopsy_Naive", "Prior_Biopsy"):
        st = strata_res[sname]
        print(f"\n--- {sname} (N_OS={st['n_os']}, N_12m={st['n_12m']}) ---")
        print(f"{'Model':<16} {'UnoC [95% CI]':>23} {'tdAUC':>7} {'IBS':>7} {'CalSlp':>7} | {'12mAUROC [95% CI]':>23} {'Brier':>7} {'Slp':>6}")
        for m in MODEL_NAMES_OS:
            o = st["os_metrics"][m]
            b = st["bin_12m_metrics"][m]
            uci = f"{o['uno_c']:.4f} [{o['ci_low']:.3f},{o['ci_high']:.3f}]"
            bci = f"{b['auroc']:.4f} [{b['ci_low']:.3f},{b['ci_high']:.3f}]"
            print(f"{m:<16} {uci:>23} {o['td_auroc_12m']:>7.4f} {o['ibs_24m']:>7.4f} {o['cox_calib_slope']:>7.3f} | {bci:>23} {b['brier']:>7.4f} {b['calib_slope']:>6.2f}")

    print("\n--- Paired Contrasts (Biopsy_Naive Primary Benchmark) ---")
    bn = strata_res["Biopsy_Naive"]
    for ck in ("M3_minus_M0", "M3_minus_M2", "M3_clean_ridge_minus_M0", "M3_clean_ridge_minus_M2", "M4_minus_M0", "M4_minus_M2", "M4_clean_minus_M0", "M4_clean_minus_M2", "M1_minus_M0", "M2_minus_M1", "M2_ED_minus_M1_ED", "M2_TC_minus_M1_TC"):
        oc = bn["os_contrasts"][ck]
        bc = bn["bin_12m_contrasts"][ck]
        print(f"  {ck:<25}: dUnoC={oc['delta_uno_c']:+.4f} [{oc['ci_low']:+.3f},{oc['ci_high']:+.3f}] p={oc['p_boot_two_sided']:.4f} | dAUC={bc['delta_auroc']:+.4f} (DeLong p={bc['delong_p']:.4f})")

    print("\n--- Control 1: b-Value Shift (UPenn b=1000 vs UCSF Biopsy-Naive b=2000) ---")
    for fk, fv in ctrl1["upenn_vs_ucsf_biopsy_naive"]["families"].items():
        print(f"  {fk:<25}: n={fv['n_features']:<5} KS_med={fv['ks_median']:.4f} | WassStd_med={fv['wass_std_median']:.4f}")
    print("  MWU tests:", {k: f"{v:.2e}" for k, v in ctrl1["upenn_vs_ucsf_biopsy_naive"]["mannwhitney_tests"].items()})

    print("\n--- Control 2: Shell-Order Permutation (100 perms, All UCSF) ---")
    for mk, mv in ctrl2.items():
        print(f"  {mk:<16}: obsUno={mv['obs_uno_c']:.4f} vs perm={mv['perm_uno_c_mean']:.4f}+/-{mv['perm_uno_c_sd']:.4f} (p={mv['perm_p_uno_c']:.3f}) | obsAUC={mv['obs_12m_auroc']:.4f} vs perm={mv['perm_12m_auroc_mean']:.4f} (p={mv['perm_p_12m_auroc']:.3f})")

    print("\n--- Control 3: Biopsy Interaction & MGMT Subgroups ---")
    for mk, mv in ctrl3["biopsy_interaction"].items():
        print(f"  Interaction {mk:<16}: lp={mv['coef_lp']:.3f}, lp*bio={mv['coef_interaction']:.3f} (p={mv['interaction_p']:.4f})")
    for st_m, sv in ctrl3["mgmt_subgroups"].items():
        print(f"  MGMT={st_m} (N={sv['n_os']}/{sv['n_12m']}): " + ", ".join(f"{m}: C={v['uno_c']:.3f}/AUC={v['auroc_12m']:.3f}" for m, v in sv["models"].items()))

    print("\n--- Top-8 Global |SHAP| ---")
    for k in ("os_M2", "os_M3_clean_ridge", "12m_M2", "12m_M3_clean_ridge"):
        print(f"  {k}: " + ", ".join(f"{x['feature']}({x['mean_abs_shap']:.4f})" for x in shap_sum[k][:5]))
    print("=" * 98)


if __name__ == "__main__":
    main()
