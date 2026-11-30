"""Read-only post-hoc M2-vs-M0 statistical & cohort audit for World Neurosurgery v3.

STRICT IMMUTABILITY LOCK:
- Zero model retraining, refitting, or alteration of frozen outputs.
- Writes ONLY to outputs/world_neurosurgery_v3_assets/posthoc_m2_vs_m0_audit.json.

Run:
    uv run python scripts/posthoc_m2_vs_m0_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, norm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from projects.p01_gbm_peritumoral.src.phase3b_locked_ucsf_validation import (  # noqa: E402
    _bootstrap_uno_ci_and_contrasts,
    _delong_roc_variance,
)

P01 = REPO / "projects/p01_gbm_peritumoral"
PROC = P01 / "data/processed"
P3B_DIR = P01 / "outputs/phase3b_results"
REPORTS = P01 / "reports"
OUT_DIR = REPO / "outputs/world_neurosurgery_v3_assets"


def _m2_minus_m0_stratum(sub: pd.DataFrame) -> dict[str, Any]:
    times = sub["os_days"].to_numpy(dtype=np.float64)
    events = sub["event"].to_numpy(dtype=np.float64)
    risks = {
        "M0": sub["os_lp_M0"].to_numpy(dtype=np.float64),
        "M2": sub["os_lp_M2"].to_numpy(dtype=np.float64),
    }
    uno_cis, uno_con = _bootstrap_uno_ci_and_contrasts(
        times, events, risks, [("M2", "M0")], n_boot=1000, seed=42
    )

    sub12 = sub[sub["mortality_12m"].notna()].reset_index(drop=True)
    y12 = sub12["mortality_12m"].to_numpy(dtype=int)
    p_m0 = sub12["m12_prob_M0"].to_numpy(dtype=np.float64)
    p_m2 = sub12["m12_prob_M2"].to_numpy(dtype=np.float64)
    aucs, cov = _delong_roc_variance(y12, np.vstack([p_m2, p_m0]))
    diff = float(aucs[0] - aucs[1])
    var_d = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se_d = float(np.sqrt(max(var_d, 1e-12)))
    z = diff / se_d
    p_delong = float(2.0 * norm.sf(abs(z)))

    return {
        "post_hoc_exploratory": True,
        "n_os": int(len(sub)),
        "n_12m": int(len(sub12)),
        "os_uno_c": {
            "M0": uno_cis["M0"],
            "M2": uno_cis["M2"],
            "M2_minus_M0": uno_con["M2_minus_M0"],
        },
        "m12_auroc": {
            "M0_auroc": round(float(aucs[1]), 4),
            "M2_auroc": round(float(aucs[0]), 4),
            "M2_minus_M0": {
                "delta_auroc": round(diff, 4),
                "ci_low": round(diff - 1.96 * se_d, 4),
                "ci_high": round(diff + 1.96 * se_d, 4),
                "se": round(se_d, 5),
                "delong_p": round(p_delong, 5),
            },
        },
    }


def _logistic_12m_interaction_audit(pred_df: pd.DataFrame) -> dict[str, Any]:
    sub = pred_df[pred_df["mortality_12m"].notna()].reset_index(drop=True)
    y = sub["mortality_12m"].to_numpy(dtype=float)
    bio = (sub["biopsy_prior_to_imaging"] == "Yes").astype(float).to_numpy()
    out: dict[str, Any] = {"post_hoc_exploratory": True, "n_12m": int(len(sub)), "models": {}}

    for m in ("M0", "M1", "M2", "M3_clean_ridge", "M4_clean"):
        p = np.clip(sub[f"m12_prob_{m}"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        lp = np.log(p / (1.0 - p))
        X_red = sm.add_constant(pd.DataFrame({"logit_p": lp, "biopsy_yes": bio}))
        X_full = sm.add_constant(
            pd.DataFrame({"logit_p": lp, "biopsy_yes": bio, "logit_p_x_biopsy_yes": lp * bio})
        )
        fit_red = sm.Logit(y, X_red).fit(disp=False)
        fit_full = sm.Logit(y, X_full).fit(disp=False)
        lrt_stat = max(0.0, 2.0 * (float(fit_full.llf) - float(fit_red.llf)))
        lrt_p = float(chi2.sf(lrt_stat, df=1))

        out["models"][m] = {
            "coef_logit_p": round(float(fit_full.params["logit_p"]), 4),
            "coef_biopsy_yes": round(float(fit_full.params["biopsy_yes"]), 4),
            "coef_interaction": round(float(fit_full.params["logit_p_x_biopsy_yes"]), 4),
            "se_interaction": round(float(fit_full.bse["logit_p_x_biopsy_yes"]), 4),
            "wald_p_interaction": round(float(fit_full.pvalues["logit_p_x_biopsy_yes"]), 5),
            "lrt_stat_interaction": round(lrt_stat, 4),
            "lrt_p_interaction": round(lrt_p, 5),
        }
    return out


def _upenn_mask_source_audit() -> dict[str, Any]:
    up_clin = pd.read_parquet(PROC / "upenn_clinical_clean.parquet")
    up_disc = pd.read_parquet(PROC / "upenn_l1h1_discordance.parquet")
    m = up_disc[["patient_id", "mask_source"]].merge(up_clin[["patient_id", "mortality_12m"]], on="patient_id", how="inner")
    assert len(m) == 430, f"Expected 430, got {len(m)}"
    vc_os = m["mask_source"].value_counts().to_dict()
    m12 = m[m["mortality_12m"].notna()]
    vc_12m = m12["mask_source"].value_counts().to_dict()
    assert int(vc_os.get("manual", 0)) + int(vc_os.get("automated", 0)) == 430
    assert int(vc_12m.get("manual", 0)) + int(vc_12m.get("automated", 0)) == 428
    return {
        "n_os_total": int(len(m)),
        "n_os_manual": int(vc_os.get("manual", 0)),
        "n_os_automated": int(vc_os.get("automated", 0)),
        "n_12m_total": int(len(m12)),
        "n_12m_manual": int(vc_12m.get("manual", 0)),
        "n_12m_automated": int(vc_12m.get("automated", 0)),
    }


def _verify_feature_and_fig5_mapping(pred_df: pd.DataFrame) -> dict[str, Any]:
    diag = json.loads((REPORTS / "phase3a_m3_signal_diagnostic.json").read_text())
    all_feats = diag["part1_all_features"]
    pairs = ("FLAIR_MD", "FLAIR_FA", "T2_MD", "T2_FA", "FLAIR_RD", "T2_RD")
    stats_per_pair: dict[str, list[str]] = {}
    for p in pairs:
        stats_per_pair[p] = sorted(
            [r["feature"][len(p) + 1 :] for r in all_feats if r["feature"].startswith(f"{p}_")]
        )
    stat_sets = {tuple(v) for v in stats_per_pair.values()}
    assert len(stat_sets) == 1 and len(next(iter(stat_sets))) == 22
    assert len(all_feats) == 132

    top4_os = [
        {
            "feature": r["feature"],
            "univ_c_oriented": r["univ_c_oriented"],
            "adj_hr_os": r["adj_hr_os"],
            "adj_lrt_p_os": r["adj_lrt_p_os"],
            "adj_fdr_q_os": r["adj_fdr_q_os"],
            "spearman_r_ED_vol": r["spearman_r_ED_vol"],
        }
        for r in all_feats
        if r["adj_lrt_p_os"] < 0.05
    ]

    sv_12 = pd.read_parquet(P3B_DIR / "shap_12m_M2.parquet")
    fcols12 = [c for c in sv_12.columns if c != "patient_id"]
    bn = pred_df[(pred_df["biopsy_prior_to_imaging"] == "No") & pred_df["mortality_12m"].notna()].merge(sv_12, on="patient_id")
    hi = bn[(bn["mortality_12m"] == 1) & (bn["os_days"] <= 180)].sort_values("m12_prob_M2", ascending=False).iloc[0]
    lo = bn[(bn["mortality_12m"] == 0) & (bn["os_days"] >= 730)].sort_values("m12_prob_M2", ascending=True).iloc[0]

    comb = np.abs(hi[fcols12].to_numpy(float)) + np.abs(lo[fcols12].to_numpy(float))
    top6 = np.argsort(-comb)[:6]
    local_feats = [
        {
            "raw_feature": fcols12[i],
            "high_risk_shap": round(float(hi[fcols12[i]]), 5),
            "low_risk_shap": round(float(lo[fcols12[i]]), 5),
        }
        for i in top6
    ]

    return {
        "source_plotting_script": str(P01 / "src/phase4_build_publication_bundle.py"),
        "discordance_pairs": list(pairs),
        "n_pairs": len(pairs),
        "n_stats_per_pair": 22,
        "statistics_per_pair": list(next(iter(stat_sets))),
        "total_discordance_features": len(all_feats),
        "top4_os_lrt_p_lt_0_05": top4_os,
        "fig5_panel_c_local_cases": {
            "high_risk_case": {
                "patient_id": str(hi["patient_id"]),
                "os_days": float(hi["os_days"]),
                "event": float(hi["event"]),
                "mortality_12m": float(hi["mortality_12m"]),
                "m12_prob_M2": round(float(hi["m12_prob_M2"]), 5),
            },
            "low_risk_case": {
                "patient_id": str(lo["patient_id"]),
                "os_days": float(lo["os_days"]),
                "event": float(lo["event"]),
                "mortality_12m": float(lo["mortality_12m"]),
                "m12_prob_M2": round(float(lo["m12_prob_M2"]), 5),
            },
            "top6_combined_shap_features": local_feats,
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_df = pd.read_parquet(P3B_DIR / "ucsf_locked_predictions.parquet")
    bn_df = pred_df[pred_df["biopsy_prior_to_imaging"] == "No"].reset_index(drop=True)

    audit = {
        "immutability_lock": {
            "read_only_audit": True,
            "zero_retraining": True,
            "source_predictions": str(P3B_DIR / "ucsf_locked_predictions.parquet"),
        },
        "m2_minus_m0_contrasts": {
            "Biopsy_Naive": _m2_minus_m0_stratum(bn_df),
            "All_UCSF": _m2_minus_m0_stratum(pred_df),
        },
        "m12_logistic_biopsy_interaction": _logistic_12m_interaction_audit(pred_df),
        "upenn_extracted_mask_sources": _upenn_mask_source_audit(),
        "feature_and_figure_verification": _verify_feature_and_fig5_mapping(pred_df),
    }

    out_path = OUT_DIR / "posthoc_m2_vs_m0_audit.json"
    out_path.write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
