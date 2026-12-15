"""Round 1 Revision Sensitivity Analysis (A4): Strictly Preoperative (No-EOR) Pipeline.

Spawn-safe (OMP_NUM_THREADS=1) sensitivity pipeline removing postoperative extent of resection
(EOR) from M0 across six tiers (M0, M1, M2, M3, M3-Ridge, M4-Clean) using 5x5 repeated stratified
CV on UPenn-GBM and locked external evaluation on UCSF-PDGM.

Run from the repository root:
    uv run --no-sync python -m scripts.r1_sensitivity_a4_preop
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Prevent OpenMP / BLAS thread oversubscription & fork mutex deadlocks
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]
UPSTREAM_P01 = REPO / "projects/p01_gbm_peritumoral"
UPSTREAM_PROC = UPSTREAM_P01 / "data/processed"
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
    integrated_brier_score,
    ipcw_td_auroc,
    uno_ipcw_c_index,
)

IBS_EVAL_TIMES = np.linspace(30.0, 730.0, 24)
PRIMARY_PAIRS = ("FLAIR_MD", "FLAIR_FA", "T2_MD", "T2_FA")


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
    return df_up, df_uc


def _build_preop_pipe(spec: dict[str, list[str]], task: str, model_key: str) -> Pipeline:
    prep = TierFeaturePreprocessor(
        m0_cols=spec["m0"],
        rad_cols=spec["rad"],
        disc_cols=spec["disc"],
        task=task,
        k_pre=200,
        max_corr=0.90,
    )
    if task == "survival":
        if model_key == "M3_clean_ridge":
            est = PenalizedCoxEstimator(random_state=42, pen_grid=(0.1, 0.5, 2.0, 10.0), l1_grid=(0.0,))
        else:
            est = PenalizedCoxEstimator(random_state=42)
    else:
        if model_key == "M3_clean_ridge":
            est = TunedLogisticEstimator(random_state=42, c_grid=(0.02, 0.1, 0.5, 2.0), l1_grid=(0.0,))
        else:
            est = TunedXGBClassifier(random_state=42)
    pipe = Pipeline([("prep", prep), ("model", est)])
    assert_pipeline_only(pipe)
    return pipe


def _eval_os_fold(args: tuple) -> dict[str, float]:
    tr_i, va_i, df_os, y_signed, times, events, spec, mkey = args
    pipe = _build_preop_pipe(spec, "survival", mkey)
    pipe.fit(df_os.iloc[tr_i], y_signed[tr_i])
    risk_va = pipe.predict(df_os.iloc[va_i])
    u_c = uno_ipcw_c_index(times[tr_i], events[tr_i], times[va_i], events[va_i], risk_va)
    td_auc = ipcw_td_auroc(times[tr_i], events[tr_i], times[va_i], events[va_i], risk_va, t_eval=365.0)
    surv_va = pipe.named_steps["model"].predict_survival_function(
        pipe.named_steps["prep"].transform(df_os.iloc[va_i]), IBS_EVAL_TIMES
    )
    ibs = integrated_brier_score(times[tr_i], events[tr_i], times[va_i], events[va_i], surv_va, IBS_EVAL_TIMES)
    return {"uno_c": u_c, "td_auc": td_auc, "ibs": ibs}


def _eval_12m_fold(args: tuple) -> dict[str, float]:
    tr_i, va_i, df_12m, y_bin, spec, mkey = args
    pipe = _build_preop_pipe(spec, "binary", mkey)
    pipe.fit(df_12m.iloc[tr_i], y_bin[tr_i])
    prob_va = pipe.predict_proba(df_12m.iloc[va_i])[:, 1]
    bm = binary_classification_metrics(y_bin[va_i], prob_va)
    return {"auroc": bm["auroc"], "brier": bm["brier"], "calib_slope": bm["calib_slope"]}


def _bootstrap_uno(
    times: np.ndarray, events: np.ndarray, risks: dict[str, np.ndarray], contrasts: list[tuple[str, str]]
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    km_c = CensoringKM().fit(times, events)
    g_left = km_c.predict(times, left_limit=True, min_prob=1e-4)
    tau = float(np.max(times[events == 1.0])) if np.any(events == 1.0) else float(np.max(times))
    ti, tj = times[:, None], times[None, :]
    ei, ej = events[:, None], events[None, :]
    comp = ((ei == 1.0) & (ti <= tau)) & ((ti < tj) | ((ti == tj) & (ej == 0.0)))
    w = (1.0 / (g_left[:, None] ** 2)) * comp.astype(np.float64)
    conc = {
        m: ((r[:, None] > r[None, :]).astype(np.float64) + 0.5 * (r[:, None] == r[None, :]).astype(np.float64)) * w
        for m, r in risks.items()
    }
    point = {m: float(np.sum(conc[m]) / np.sum(w)) for m in risks}
    n = len(times)
    rng = np.random.default_rng(42)
    n_boot = 1000
    bvals = {m: np.empty(n_boot) for m in risks}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        den = float(np.sum(w[np.ix_(idx, idx)]))
        for m in risks:
            bvals[m][b] = float(np.sum(conc[m][np.ix_(idx, idx)])) / den if den > 0 else np.nan
    cis = {}
    for m, arr in bvals.items():
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        cis[m] = {"uno_c": round(point[m], 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}
    cons = {}
    for a, bm in contrasts:
        diff = bvals[a] - bvals[bm]
        diff = diff[np.isfinite(diff)]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        p = 2.0 * min(float(np.mean(diff <= 0.0)), float(np.mean(diff >= 0.0)))
        cons[f"{a}_minus_{bm}"] = {
            "delta_uno_c": round(point[a] - point[bm], 4),
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
            "p_boot_two_sided": round(min(1.0, p), 5),
        }
    return cis, cons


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


def _delong(y_true: np.ndarray, probs: dict[str, np.ndarray], contrasts: list[tuple[str, str]]):
    names = list(probs.keys())
    mat = np.vstack([probs[k] for k in names])
    pos = y_true == 1
    neg = y_true == 0
    m, n = int(pos.sum()), int(neg.sum())
    k = mat.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    ord_p = np.concatenate([mat[:, pos], mat[:, neg]], axis=1)
    for r in range(k):
        tx[r] = _delong_midrank(ord_p[r, :m])
        ty[r] = _delong_midrank(ord_p[r, m:])
        tz[r] = _delong_midrank(ord_p[r, :])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    imap = {nm: i for i, nm in enumerate(names)}
    cis = {}
    for i, nm in enumerate(names):
        se = float(np.sqrt(max(cov[i, i], 1e-12)))
        cis[nm] = {"auroc": round(float(aucs[i]), 4), "ci_low": round(float(aucs[i] - 1.96 * se), 4), "ci_high": round(float(aucs[i] + 1.96 * se), 4)}
    cons = {}
    for a, bm in contrasts:
        ia, ib = imap[a], imap[bm]
        diff = float(aucs[ia] - aucs[ib])
        se_d = float(np.sqrt(max(float(cov[ia, ia] + cov[ib, ib] - 2.0 * cov[ia, ib]), 1e-12)))
        p = float(2.0 * norm.sf(abs(diff / se_d)))
        cons[f"{a}_minus_{bm}"] = {
            "delta_auroc": round(diff, 4),
            "ci_low": round(diff - 1.96 * se_d, 4),
            "ci_high": round(diff + 1.96 * se_d, 4),
            "delong_p": round(p, 5),
        }
    return cis, cons


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_up, df_uc = _load_cohorts()

    m0_preop = ["age", "sex_male", "NCR_vol_mm3", "ED_vol_mm3", "ET_vol_mm3", "TC_vol_mm3", "ED_to_ET_ratio", "ED_to_TC_ratio"]
    assert "eor_gtr" not in m0_preop
    m1_prefixes = ("T1_ED__", "T1_TC__", "T1ce_ED__", "T1ce_TC__", "T2_ED__", "T2_TC__", "FLAIR_ED__", "FLAIR_TC__")
    dti_prefixes = ("FA_ED__", "FA_TC__", "MD_ED__", "MD_TC__", "AD_ED__", "AD_TC__", "RD_ED__", "RD_TC__")
    rad_cols_up = [c for c in df_up.columns if c.startswith(m1_prefixes + dti_prefixes)]
    m1_rad = sorted([c for c in rad_cols_up if c.startswith(m1_prefixes)])
    m2_rad = sorted(rad_cols_up)
    disc_prefixes = ("FLAIR_MD_", "FLAIR_FA_", "T2_MD_", "T2_FA_")
    m3_disc = sorted([c for c in df_up.columns if c.startswith(disc_prefixes)]) + ["S1_valid", "S2_valid", "S3_valid", "S4_valid"]
    core_slopes = [f"{p}_{m}_theilsen_slope" for p in PRIMARY_PAIRS for m in ("rho", "nmi")]

    specs = {
        "M0": {"m0": m0_preop, "rad": [], "disc": []},
        "M1": {"m0": m0_preop, "rad": m1_rad, "disc": []},
        "M2": {"m0": m0_preop, "rad": m2_rad, "disc": []},
        "M3": {"m0": m0_preop, "rad": [], "disc": m3_disc},
        "M3_clean_ridge": {"m0": m0_preop, "rad": [], "disc": core_slopes},
        "M4_clean": {"m0": m0_preop, "rad": m2_rad, "disc": core_slopes},
    }

    df_up_12m = df_up[df_up["mortality_12m"].notna()].reset_index(drop=True)
    times_up = df_up["os_days"].to_numpy(float)
    events_up = df_up["event"].to_numpy(float)
    y_os_up = np.where(events_up == 1.0, times_up, -times_up)
    y_12m_up = df_up_12m["mortality_12m"].to_numpy(int)

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    splits_os = list(rskf.split(df_up, events_up.astype(int)))
    splits_12m = list(rskf.split(df_up_12m, y_12m_up))

    ctx = mp.get_context("spawn")
    cv_out: dict[str, Any] = {}
    os_pipes: dict[str, Pipeline] = {}
    bin_pipes: dict[str, Pipeline] = {}

    for mkey, spec in specs.items():
        tm = time.perf_counter()
        os_cols = list(dict.fromkeys(spec["m0"] + spec["rad"] + spec["disc"]))
        df_up_sub = df_up[os_cols].copy()
        df_12m_sub = df_up_12m[os_cols].copy()

        os_jobs = [(tr_i, va_i, df_up_sub, y_os_up, times_up, events_up, spec, mkey) for tr_i, va_i in splits_os]
        b_jobs = [(tr_i, va_i, df_12m_sub, y_12m_up, spec, mkey) for tr_i, va_i in splits_12m]
        with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
            os_res = list(ex.map(_eval_os_fold, os_jobs))
            b_res = list(ex.map(_eval_12m_fold, b_jobs))

        cv_out[mkey] = {
            "os_uno_c_mean": round(float(np.mean([r["uno_c"] for r in os_res])), 4),
            "os_uno_c_sd": round(float(np.std([r["uno_c"] for r in os_res], ddof=1)), 4),
            "os_td_auc_12m_mean": round(float(np.mean([r["td_auc"] for r in os_res])), 4),
            "os_ibs_24m_mean": round(float(np.mean([r["ibs"] for r in os_res])), 4),
            "bin12m_auroc_mean": round(float(np.mean([r["auroc"] for r in b_res])), 4),
            "bin12m_auroc_sd": round(float(np.std([r["auroc"] for r in b_res], ddof=1)), 4),
            "bin12m_brier_mean": round(float(np.mean([r["brier"] for r in b_res])), 4),
        }

        p_os = _build_preop_pipe(spec, "survival", mkey)
        p_os.fit(df_up_sub, y_os_up)
        os_pipes[mkey] = p_os

        p_12 = _build_preop_pipe(spec, "binary", mkey)
        p_12.fit(df_12m_sub, y_12m_up)
        bin_pipes[mkey] = p_12

        print(
            f"  [A4 CV] {mkey:<15} ({time.perf_counter()-tm:.1f}s): OS UnoC={cv_out[mkey]['os_uno_c_mean']} (SD {cv_out[mkey]['os_uno_c_sd']}), "
            f"12m AUROC={cv_out[mkey]['bin12m_auroc_mean']} (SD {cv_out[mkey]['bin12m_auroc_sd']})",
            flush=True,
        )

    contrasts = [
        ("M2", "M0"), ("M2", "M1"), ("M1", "M0"),
        ("M3", "M0"), ("M3", "M2"), ("M3_clean_ridge", "M0"), ("M3_clean_ridge", "M2"),
        ("M4_clean", "M0"), ("M4_clean", "M2"),
    ]
    ext_strata: dict[str, Any] = {}
    for sname, mask in (
        ("All_UCSF", np.ones(len(df_uc), dtype=bool)),
        ("Biopsy_Naive", (df_uc["biopsy_prior_to_imaging"] == "No").to_numpy()),
        ("Prior_Biopsy", (df_uc["biopsy_prior_to_imaging"] == "Yes").to_numpy()),
    ):
        sub = df_uc.loc[mask].reset_index(drop=True)
        t = sub["os_days"].to_numpy(float)
        e = sub["event"].to_numpy(float)
        risks = {m: os_pipes[m].predict(sub) for m in specs}
        uno_cis, os_con = _bootstrap_uno(t, e, risks, contrasts)

        os_m = {}
        for m in specs:
            r = risks[m]
            td = ipcw_td_auroc(t, e, t, e, r, 365.0)
            surv = os_pipes[m].named_steps["model"].predict_survival_function(
                os_pipes[m].named_steps["prep"].transform(sub), IBS_EVAL_TIMES
            )
            ibs = integrated_brier_score(t, e, t, e, surv, IBS_EVAL_TIMES)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c_cal = CoxPHFitter(penalizer=1e-4).fit(
                    pd.DataFrame({"lp": r, "T": t, "E": e}), "T", "E", show_progress=False
                )
            os_m[m] = {
                **uno_cis[m],
                "td_auroc_12m": round(td, 4),
                "ibs_24m": round(ibs, 4),
                "cox_calib_slope": round(float(c_cal.params_["lp"]), 4),
            }

        sub12 = sub[sub["mortality_12m"].notna()].reset_index(drop=True)
        y12 = sub12["mortality_12m"].to_numpy(int)
        probs = {m: bin_pipes[m].predict_proba(sub12)[:, 1] for m in specs}
        auc_cis, bin_con = _delong(y12, probs, contrasts)

        b_m = {}
        for m in specs:
            bm = binary_classification_metrics(y12, probs[m])
            dca = decision_curve_net_benefit(y12, probs[m])
            b_m[m] = {
                **auc_cis[m],
                "brier": round(bm["brier"], 4),
                "calib_slope": round(bm["calib_slope"], 4),
                "calib_intercept": round(bm["calib_intercept"], 4),
                "mean_dca_nb_15_60": round(float(np.mean([d["net_benefit"] for d in dca])), 4),
                "mean_dca_treat_all_15_60": round(float(np.mean([d["treat_all"] for d in dca])), 4),
            }

        ext_strata[sname] = {
            "n_os": int(len(sub)),
            "n_12m": int(len(sub12)),
            "os_metrics": os_m,
            "os_contrasts": os_con,
            "bin_12m_metrics": b_m,
            "bin_12m_contrasts": bin_con,
        }

    # Prior-biopsy interactions (unadjusted & age-adjusted)
    bio = (df_uc["biopsy_prior_to_imaging"] == "Yes").astype(float).to_numpy()
    age_z = ((df_uc["age"] - df_uc["age"].mean()) / df_uc["age"].std(ddof=1)).to_numpy(float)
    t_all = df_uc["os_days"].to_numpy(float)
    e_all = df_uc["event"].to_numpy(float)
    m12_mask = df_uc["mortality_12m"].notna().to_numpy()
    y12_all = df_uc.loc[m12_mask, "mortality_12m"].to_numpy(float)

    preop_inter: dict[str, Any] = {}
    for m in ("M0", "M1", "M2", "M3_clean_ridge", "M4_clean"):
        lp = os_pipes[m].predict(df_uc)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c_un = CoxPHFitter(penalizer=1e-4).fit(
                pd.DataFrame({"lp": lp, "bio": bio, "inter": lp * bio, "T": t_all, "E": e_all}),
                "T", "E", show_progress=False,
            )
            c_adj = CoxPHFitter(penalizer=1e-4).fit(
                pd.DataFrame({"lp": lp, "bio": bio, "inter": lp * bio, "age_z": age_z, "T": t_all, "E": e_all}),
                "T", "E", show_progress=False,
            )
        p12 = np.clip(bin_pipes[m].predict_proba(df_uc.loc[m12_mask])[:, 1], 1e-6, 1.0 - 1e-6)
        lg = np.log(p12 / (1.0 - p12))
        b12 = bio[m12_mask]
        a12 = age_z[m12_mask]
        f_un = sm.Logit(y12_all, sm.add_constant(pd.DataFrame({"lg": lg, "bio": b12, "inter": lg * b12}))).fit(disp=False)
        f_adj = sm.Logit(y12_all, sm.add_constant(pd.DataFrame({"lg": lg, "bio": b12, "inter": lg * b12, "age_z": a12}))).fit(disp=False)
        preop_inter[m] = {
            "cox_unadj_coef": round(float(c_un.params_["inter"]), 4),
            "cox_unadj_p": round(float(c_un.summary.loc["inter", "p"]), 5),
            "cox_age_adj_coef": round(float(c_adj.params_["inter"]), 4),
            "cox_age_adj_p": round(float(c_adj.summary.loc["inter", "p"]), 5),
            "logit_unadj_coef": round(float(f_un.params["inter"]), 4),
            "logit_unadj_p": round(float(f_un.pvalues["inter"]), 5),
            "logit_age_adj_coef": round(float(f_adj.params["inter"]), 4),
            "logit_age_adj_p": round(float(f_adj.pvalues["inter"]), 5),
        }

    # MGMT subgroups
    mgmt_preop: dict[str, Any] = {}
    for st in ("methylated", "unmethylated"):
        sub = df_uc[df_uc["mgmt_status"] == st].reset_index(drop=True)
        sub12 = sub[sub["mortality_12m"].notna()].reset_index(drop=True)
        t_s, e_s = sub["os_days"].to_numpy(float), sub["event"].to_numpy(float)
        y12_s = sub12["mortality_12m"].to_numpy(int)
        mgmt_preop[st] = {"n_os": len(sub), "n_12m": len(sub12), "models": {}}
        for m in ("M0", "M1", "M2"):
            mgmt_preop[st]["models"][m] = {
                "uno_c": round(uno_ipcw_c_index(t_s, e_s, t_s, e_s, os_pipes[m].predict(sub)), 4),
                "auroc_12m": round(float(roc_auc_score(y12_s, bin_pipes[m].predict_proba(sub12)[:, 1])), 4),
            }

    out = {
        "m0_preop_features": m0_preop,
        "upenn_5x5_cv": cv_out,
        "ucsf_external_strata": ext_strata,
        "biopsy_interaction": preop_inter,
        "mgmt_subgroups": mgmt_preop,
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "a4_preop_no_eor_sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Write combined manifest
    manifest = {
        "completed": True,
        "a4_wall_clock_sec": out["wall_clock_sec"],
        "outputs": [
            "a1_biopsy_casemix_adjusted.json",
            "a2_censoring_and_ipcw.json",
            "SuppTable6_censoring_comparison.csv",
            "a3_dca_ci_and_control1_boot.json",
            "a4_preop_no_eor_sensitivity.json",
        ],
    }
    (OUT_DIR / "revision_sensitivity_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    bn = ext_strata["Biopsy_Naive"]
    print(f"\nA4 COMPLETE in {out['wall_clock_sec']}s!", flush=True)
    print(f"  Biopsy-Naive OS UnoC: M0={bn['os_metrics']['M0']['uno_c']}, M1={bn['os_metrics']['M1']['uno_c']}, "
          f"M2={bn['os_metrics']['M2']['uno_c']} (M2-M1 p={bn['os_contrasts']['M2_minus_M1']['p_boot_two_sided']}, "
          f"M2-M0 p={bn['os_contrasts']['M2_minus_M0']['p_boot_two_sided']}), M3={bn['os_metrics']['M3']['uno_c']}", flush=True)
    print(f"  Biopsy-Naive 12m AUROC: M0={bn['bin_12m_metrics']['M0']['auroc']}, M1={bn['bin_12m_metrics']['M1']['auroc']}, "
          f"M2={bn['bin_12m_metrics']['M2']['auroc']} (M2-M0 p={bn['bin_12m_contrasts']['M2_minus_M0']['delong_p']}), "
          f"M3={bn['bin_12m_metrics']['M3']['auroc']}", flush=True)


if __name__ == "__main__":
    main()
