"""Phase 3A: UPenn-GBM 5x5 Repeated Stratified CV, M0-M4 Ablation, and Model Freezing.

STRICT BLINDING: Never reads, opens, or touches any UCSF-PDGM file.

Run:
    uv run python projects/p01_gbm_peritumoral/src/phase3a_upenn_cv_and_freeze.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from core.feature_pipeline import (  # noqa: E402
    PenalizedCoxEstimator,
    TierFeaturePreprocessor,
    TunedLogisticEstimator,
    TunedXGBClassifier,
    XGBCoxEstimator,
)
from core.leakage_guard import assert_pipeline_only, audit_auc_suspicion  # noqa: E402
from core.survival_metrics import (  # noqa: E402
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
REPORTS = P01 / "reports"

UPENN_CLIN = PROC / "upenn_clinical_clean.parquet"
UPENN_DISC = PROC / "upenn_l1h1_discordance.parquet"
UPENN_RAD = PROC / "upenn_m1_m2_ibsi_radiomics.parquet"

IBS_EVAL_TIMES = np.linspace(30.0, 730.0, 24)

FORBIDDEN_COLS = {
    "mgmt_status",
    "os_days",
    "event",
    "mortality_12m",
    "cohort",
    "patient_id",
    "scan_id",
    "mask_source",
    "et_label_used",
    "ED_valid_dti_voxels",
    "ED_invalid_dti_pct",
    "S4_median_dist_mm",
}


def _load_and_sanitize_upenn() -> tuple[pd.DataFrame, dict[str, dict[str, list[str]]]]:
    """Inner join UPenn tables and build strictly sanitized M0-M4 feature specs."""
    clin = pd.read_parquet(UPENN_CLIN)
    disc = pd.read_parquet(UPENN_DISC).drop(columns=["cohort", "mask_source"], errors="ignore")
    rad = pd.read_parquet(UPENN_RAD).drop(columns=["cohort", "mask_source"], errors="ignore")

    df = clin.merge(disc, on="patient_id", how="inner").merge(rad, on="patient_id", how="inner")
    assert df["patient_id"].is_unique, "Duplicate patient_id after merge!"
    assert len(df) == 430, f"Expected N_OS=430, got {len(df)}"
    assert int(df["mortality_12m"].notna().sum()) == 428, "Expected N_12m=428"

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
    m1_prefixes = ("T1_ED__", "T1_TC__", "T1ce_ED__", "T1ce_TC__", "T2_ED__", "T2_TC__", "FLAIR_ED__", "FLAIR_TC__")
    dti_prefixes = ("FA_ED__", "FA_TC__", "MD_ED__", "MD_TC__", "AD_ED__", "AD_TC__", "RD_ED__", "RD_TC__")

    m1_rad = sorted([c for c in rad.columns if c.startswith(m1_prefixes)])
    m2_rad = sorted([c for c in rad.columns if c.startswith(m1_prefixes + dti_prefixes)])

    disc_prefixes = ("FLAIR_MD_", "FLAIR_FA_", "T2_MD_", "T2_FA_")
    m3_disc = sorted([c for c in disc.columns if c.startswith(disc_prefixes)]) + [
        "S1_valid",
        "S2_valid",
        "S3_valid",
        "S4_valid",
    ]

    tiers = {
        "M0": {"m0": m0_cols, "rad": [], "disc": []},
        "M1": {"m0": m0_cols, "rad": m1_rad, "disc": []},
        "M2": {"m0": m0_cols, "rad": m2_rad, "disc": []},
        "M3": {"m0": m0_cols, "rad": [], "disc": m3_disc},
        "M4": {"m0": m0_cols, "rad": m2_rad, "disc": m3_disc},
    }

    # Explicit zero-forbidden assertion
    for tname, spec in tiers.items():
        all_cols = spec["m0"] + spec["rad"] + spec["disc"]
        bad = [
            c
            for c in all_cols
            if c in FORBIDDEN_COLS
            or c.startswith("audit_raw__")
            or c.startswith("FLAIR_RD_")
            or c.startswith("T2_RD_")
            or c.endswith("_voxels")
        ]
        assert not bad, f"Forbidden columns in {tname}: {bad}"

    return df.reset_index(drop=True), tiers


def _build_pipeline(tier_spec: dict[str, list[str]], task: str, family: str) -> Pipeline:
    prep = TierFeaturePreprocessor(
        m0_cols=tier_spec["m0"],
        rad_cols=tier_spec["rad"],
        disc_cols=tier_spec["disc"],
        task=task,
        k_pre=200,
        max_corr=0.90,
    )
    if task == "survival":
        est = PenalizedCoxEstimator(random_state=42) if family == "cox_en" else XGBCoxEstimator(random_state=42)
    else:
        est = TunedLogisticEstimator(random_state=42) if family == "logit_en" else TunedXGBClassifier(random_state=42)
    pipe = Pipeline([("prep", prep), ("model", est)])
    assert_pipeline_only(pipe)
    return pipe


def _eval_os_fold(args: tuple[int, np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, list[str]], str, str]) -> dict[str, Any]:
    fold_id, tr_i, va_i, X_df, y_signed, times, events, tier_spec, tier_name, family = args
    pipe = _build_pipeline(tier_spec, task="survival", family=family)
    pipe.fit(X_df.iloc[tr_i], y_signed[tr_i])

    risk_va = pipe.predict(X_df.iloc[va_i])
    surv_va = pipe.named_steps["model"].predict_survival_function(
        pipe.named_steps["prep"].transform(X_df.iloc[va_i]), IBS_EVAL_TIMES
    )

    h_c = harrell_c_index(times[va_i], events[va_i], risk_va)
    u_c = uno_ipcw_c_index(times[tr_i], events[tr_i], times[va_i], events[va_i], risk_va)
    td_auc = ipcw_td_auroc(times[tr_i], events[tr_i], times[va_i], events[va_i], risk_va, t_eval=365.0)
    ibs = integrated_brier_score(times[tr_i], events[tr_i], times[va_i], events[va_i], surv_va, IBS_EVAL_TIMES)

    alert_u = audit_auc_suspicion(u_c, f"OS_{tier_name}_{family}_fold{fold_id}_uno")
    alert_td = audit_auc_suspicion(td_auc, f"OS_{tier_name}_{family}_fold{fold_id}_tdAUC")
    return {
        "fold_id": fold_id,
        "va_idx": va_i,
        "risk_va": risk_va,
        "harrell_c": h_c,
        "uno_c": u_c,
        "td_auroc_12m": td_auc,
        "ibs_24m": ibs,
        "alerts": [a for a in (alert_u, alert_td) if a != "OK"],
    }


def _eval_12m_fold(args: tuple[int, np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, dict[str, list[str]], str, str]) -> dict[str, Any]:
    fold_id, tr_i, va_i, X_df, y_bin, tier_spec, tier_name, family = args
    pipe = _build_pipeline(tier_spec, task="binary", family=family)
    pipe.fit(X_df.iloc[tr_i], y_bin[tr_i])

    prob_va = pipe.predict_proba(X_df.iloc[va_i])[:, 1]
    bm = binary_classification_metrics(y_bin[va_i], prob_va)
    alert = audit_auc_suspicion(bm["auroc"], f"12m_{tier_name}_{family}_fold{fold_id}_auroc")
    return {
        "fold_id": fold_id,
        "va_idx": va_i,
        "prob_va": prob_va,
        "auroc": bm["auroc"],
        "brier": bm["brier"],
        "calib_intercept": bm["calib_intercept"],
        "calib_slope": bm["calib_slope"],
        "alerts": [alert] if alert != "OK" else [],
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _top_features(pipe: Pipeline, top_n: int = 10) -> list[dict[str, Any]]:
    names = pipe.named_steps["prep"].selected_feature_names_
    model = pipe.named_steps["model"]
    if hasattr(model, "coef_"):
        vals = model.coef_
        order = np.argsort(-np.abs(vals))[:top_n]
        return [{"feature": names[i], "coef": round(float(vals[i]), 5)} for i in order]
    if hasattr(model, "model_") and hasattr(model.model_, "feature_importances_"):
        vals = model.model_.feature_importances_
        order = np.argsort(-vals)[:top_n]
        return [{"feature": names[i], "importance": round(float(vals[i]), 5)} for i in order]
    return []


def main() -> None:
    t0 = time.perf_counter()
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    df_os, tiers = _load_and_sanitize_upenn()
    df_12m = df_os[df_os["mortality_12m"].notna()].reset_index(drop=True)

    times_os = df_os["os_days"].to_numpy(dtype=np.float64)
    events_os = df_os["event"].to_numpy(dtype=np.float64)
    y_signed_os = np.where(events_os == 1.0, times_os, -times_os)
    y_bin_12m = df_12m["mortality_12m"].to_numpy(dtype=int)

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    splits_os = list(rskf.split(df_os, events_os.astype(int)))
    splits_12m = list(rskf.split(df_12m, y_bin_12m))

    all_alerts: list[str] = []
    oof_df_os = df_os[["patient_id"]].copy()
    oof_df_12m = df_12m[["patient_id"]].copy()

    # 1. Continuous OS 5x5 CV
    os_results: dict[str, dict[str, Any]] = {}
    os_fold_vectors: dict[str, dict[str, np.ndarray]] = {}
    for family in ("cox_en", "xgb_cox"):
        os_results[family] = {}
        os_fold_vectors[family] = {}
        for tname, spec in tiers.items():
            jobs = [
                (fid, tr_i, va_i, df_os, y_signed_os, times_os, events_os, spec, tname, family)
                for fid, (tr_i, va_i) in enumerate(splits_os)
            ]
            with ProcessPoolExecutor(max_workers=8) as ex:
                res_list = list(ex.map(_eval_os_fold, jobs))

            # Aggregate OOF risk across 5 repeats per patient
            oof_sum = np.zeros(len(df_os), dtype=np.float64)
            oof_cnt = np.zeros(len(df_os), dtype=np.float64)
            for r in res_list:
                oof_sum[r["va_idx"]] += r["risk_va"]
                oof_cnt[r["va_idx"]] += 1.0
                all_alerts.extend(r["alerts"])
            oof_risk = oof_sum / oof_cnt
            oof_df_os[f"os_oof_risk_{tname}_{family}"] = oof_risk

            uno_arr = np.array([r["uno_c"] for r in res_list])
            har_arr = np.array([r["harrell_c"] for r in res_list])
            td_arr = np.array([r["td_auroc_12m"] for r in res_list])
            ibs_arr = np.array([r["ibs_24m"] for r in res_list])
            os_fold_vectors[family][tname] = uno_arr

            os_results[family][tname] = {
                "harrell_c_mean": round(float(np.mean(har_arr)), 4),
                "harrell_c_sd": round(float(np.std(har_arr, ddof=1)), 4),
                "uno_c_mean": round(float(np.mean(uno_arr)), 4),
                "uno_c_sd": round(float(np.std(uno_arr, ddof=1)), 4),
                "td_auroc_12m_mean": round(float(np.mean(td_arr)), 4),
                "td_auroc_12m_sd": round(float(np.std(td_arr, ddof=1)), 4),
                "ibs_24m_mean": round(float(np.mean(ibs_arr)), 4),
                "ibs_24m_sd": round(float(np.std(ibs_arr, ddof=1)), 4),
                "pooled_oof_harrell_c": round(harrell_c_index(times_os, events_os, oof_risk), 4),
            }
            print(f"  [OS]  {family:<8} {tname}: UnoC={np.mean(uno_arr):.4f}+/-{np.std(uno_arr, ddof=1):.4f}, tdAUC={np.mean(td_arr):.4f}, IBS={np.mean(ibs_arr):.4f}", flush=True)

    # 2. 12m Binary OS 5x5 CV
    bin_results: dict[str, dict[str, Any]] = {}
    bin_fold_vectors: dict[str, dict[str, np.ndarray]] = {}
    for family in ("logit_en", "xgb_clf"):
        bin_results[family] = {}
        bin_fold_vectors[family] = {}
        for tname, spec in tiers.items():
            jobs = [
                (fid, tr_i, va_i, df_12m, y_bin_12m, spec, tname, family)
                for fid, (tr_i, va_i) in enumerate(splits_12m)
            ]
            with ProcessPoolExecutor(max_workers=8) as ex:
                res_list = list(ex.map(_eval_12m_fold, jobs))

            oof_sum = np.zeros(len(df_12m), dtype=np.float64)
            oof_cnt = np.zeros(len(df_12m), dtype=np.float64)
            for r in res_list:
                oof_sum[r["va_idx"]] += r["prob_va"]
                oof_cnt[r["va_idx"]] += 1.0
                all_alerts.extend(r["alerts"])
            oof_prob = oof_sum / oof_cnt
            oof_df_12m[f"m12_oof_prob_{tname}_{family}"] = oof_prob

            auc_arr = np.array([r["auroc"] for r in res_list])
            bri_arr = np.array([r["brier"] for r in res_list])
            slp_arr = np.array([r["calib_slope"] for r in res_list])
            bin_fold_vectors[family][tname] = auc_arr

            pooled = binary_classification_metrics(y_bin_12m, oof_prob)
            bin_results[family][tname] = {
                "auroc_mean": round(float(np.mean(auc_arr)), 4),
                "auroc_sd": round(float(np.std(auc_arr, ddof=1)), 4),
                "brier_mean": round(float(np.mean(bri_arr)), 4),
                "brier_sd": round(float(np.std(bri_arr, ddof=1)), 4),
                "calib_slope_mean": round(float(np.mean(slp_arr)), 4),
                "pooled_oof_auroc": round(pooled["auroc"], 4),
                "pooled_oof_brier": round(pooled["brier"], 4),
                "pooled_dca": decision_curve_net_benefit(y_bin_12m, oof_prob),
            }
            print(f"  [12m] {family:<8} {tname}: AUROC={np.mean(auc_arr):.4f}+/-{np.std(auc_arr, ddof=1):.4f}, Brier={np.mean(bri_arr):.4f}, Slope={np.mean(slp_arr):.3f}", flush=True)

    # 3. Primary Family Selection
    os_family_means = {
        fam: float(np.mean([os_results[fam][t]["uno_c_mean"] for t in tiers])) for fam in ("cox_en", "xgb_cox")
    }
    primary_os_family = max(os_family_means, key=lambda f: os_family_means[f])

    bin_family_means = {
        fam: float(np.mean([bin_results[fam][t]["auroc_mean"] for t in tiers])) for fam in ("logit_en", "xgb_clf")
    }
    primary_bin_family = max(bin_family_means, key=lambda f: bin_family_means[f])

    # Paired increments on selected primary families
    def _paired_delta(vec_a: np.ndarray, vec_b: np.ndarray) -> dict[str, Any]:
        diff = vec_a - vec_b
        try:
            _, pval = wilcoxon(diff)
        except ValueError:
            pval = 1.0
        return {
            "delta_mean": round(float(np.mean(diff)), 4),
            "delta_sd": round(float(np.std(diff, ddof=1)), 4),
            "wilcoxon_p": float(pval),
        }

    paired_os = {
        f"{a}_minus_{b}": _paired_delta(os_fold_vectors[primary_os_family][a], os_fold_vectors[primary_os_family][b])
        for a, b in (("M3", "M0"), ("M3", "M2"), ("M4", "M0"), ("M4", "M2"))
    }
    paired_bin = {
        f"{a}_minus_{b}": _paired_delta(bin_fold_vectors[primary_bin_family][a], bin_fold_vectors[primary_bin_family][b])
        for a, b in (("M3", "M0"), ("M3", "M2"), ("M4", "M0"), ("M4", "M2"))
    }

    # 4. Freeze all 5 tiers on 100% of UPenn-GBM
    frozen_info: dict[str, Any] = {"os": {}, "12m": {}}
    checksums: dict[str, str] = {}
    for tname, spec in tiers.items():
        # OS
        p_os = _build_pipeline(spec, task="survival", family=primary_os_family)
        p_os.fit(df_os, y_signed_os)
        os_path = FREEZE_DIR / f"frozen_os_{tname}.joblib"
        joblib.dump(p_os, os_path)
        checksums[os_path.name] = _sha256(os_path)
        frozen_info["os"][tname] = {
            "path": str(os_path),
            "best_params": p_os.named_steps["model"].best_params_,
            "n_features_retained": len(p_os.named_steps["prep"].selected_feature_names_),
            "features_retained": p_os.named_steps["prep"].selected_feature_names_,
            "top10": _top_features(p_os, 10),
        }

        # 12m
        p_12m = _build_pipeline(spec, task="binary", family=primary_bin_family)
        p_12m.fit(df_12m, y_bin_12m)
        b_path = FREEZE_DIR / f"frozen_12m_{tname}.joblib"
        joblib.dump(p_12m, b_path)
        checksums[b_path.name] = _sha256(b_path)
        frozen_info["12m"][tname] = {
            "path": str(b_path),
            "best_params": p_12m.named_steps["model"].best_params_,
            "n_features_retained": len(p_12m.named_steps["prep"].selected_feature_names_),
            "features_retained": p_12m.named_steps["prep"].selected_feature_names_,
            "top10": _top_features(p_12m, 10),
        }

    oof_merged = oof_df_os.merge(oof_df_12m, on="patient_id", how="left")
    oof_path = FREEZE_DIR / "phase3a_oof_predictions.parquet"
    oof_merged.to_parquet(oof_path, index=False)

    manifest = {
        "ucsf_accessed": False,
        "n_upenn_os": int(len(df_os)),
        "n_upenn_12m": int(len(df_12m)),
        "cv_scheme": "RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)",
        "leakage_alerts": all_alerts,
        "os_cv_results": os_results,
        "bin_12m_cv_results": bin_results,
        "os_family_mean_uno_c": {k: round(v, 4) for k, v in os_family_means.items()},
        "bin_family_mean_auroc": {k: round(v, 4) for k, v in bin_family_means.items()},
        "selected_primary_os_family": primary_os_family,
        "selected_primary_12m_family": primary_bin_family,
        "paired_increments_os_uno_c": paired_os,
        "paired_increments_12m_auroc": paired_bin,
        "frozen_models": frozen_info,
        "sha256_checksums": checksums,
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
    }
    manifest_path = FREEZE_DIR / "phase3a_freeze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nPhase 3A complete in {manifest['wall_clock_sec']}s | Primary OS={primary_os_family}, Primary 12m={primary_bin_family} | Alerts={len(all_alerts)}")


if __name__ == "__main__":
    main()
