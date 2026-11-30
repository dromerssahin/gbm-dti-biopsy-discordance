"""Phase 3A Supplemental Freezing: Clean Ridge M3/M4 & Compartment Companions.

STRICT BLINDING: Never reads, opens, or touches any UCSF-PDGM file.
Does NOT overwrite existing frozen_os_{M0..M4}.joblib or frozen_12m_{M0..M4}.joblib.

Run:
    uv run python projects/p01_gbm_peritumoral/src/phase3a_supplement_freeze.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from core.feature_pipeline import (  # noqa: E402
    PenalizedCoxEstimator,
    TierFeaturePreprocessor,
    TunedLogisticEstimator,
    TunedXGBClassifier,
)
from core.leakage_guard import assert_pipeline_only  # noqa: E402

P01 = REPO / "projects/p01_gbm_peritumoral"
PROC = P01 / "data/processed"
FREEZE_DIR = P01 / "outputs/frozen_models_p3a"

UPENN_CLIN = PROC / "upenn_clinical_clean.parquet"
UPENN_DISC = PROC / "upenn_l1h1_discordance.parquet"
UPENN_RAD = PROC / "upenn_m1_m2_ibsi_radiomics.parquet"

PRIMARY_PAIRS = ("FLAIR_MD", "FLAIR_FA", "T2_MD", "T2_FA")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_upenn() -> tuple[pd.DataFrame, dict[str, dict[str, list[str]]]]:
    clin = pd.read_parquet(UPENN_CLIN)
    disc = pd.read_parquet(UPENN_DISC).drop(columns=["cohort", "mask_source"], errors="ignore")
    rad = pd.read_parquet(UPENN_RAD).drop(columns=["cohort", "mask_source"], errors="ignore")
    df = clin.merge(disc, on="patient_id", how="inner").merge(rad, on="patient_id", how="inner")
    assert df["patient_id"].is_unique and len(df) == 430
    assert int(df["mortality_12m"].notna().sum()) == 428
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
    core_slopes = [f"{p}_{m}_theilsen_slope" for p in PRIMARY_PAIRS for m in ("rho", "nmi")]

    mri_tc = sorted([c for c in rad.columns if c.startswith(("T1_TC__", "T1ce_TC__", "T2_TC__", "FLAIR_TC__"))])
    mri_ed = sorted([c for c in rad.columns if c.startswith(("T1_ED__", "T1ce_ED__", "T2_ED__", "FLAIR_ED__"))])
    dti_tc = sorted([c for c in rad.columns if c.startswith(("FA_TC__", "MD_TC__", "AD_TC__", "RD_TC__"))])
    dti_ed = sorted([c for c in rad.columns if c.startswith(("FA_ED__", "MD_ED__", "AD_ED__", "RD_ED__"))])

    m2_all = sorted(mri_tc + mri_ed + dti_tc + dti_ed)

    specs = {
        "M3_clean": {"m0": m0_cols, "rad": [], "disc": core_slopes},
        "M4_clean": {"m0": m0_cols, "rad": m2_all, "disc": core_slopes},
        "M1_TC": {"m0": m0_cols, "rad": mri_tc, "disc": []},
        "M1_ED": {"m0": m0_cols, "rad": mri_ed, "disc": []},
        "M2_TC": {"m0": m0_cols, "rad": sorted(mri_tc + dti_tc), "disc": []},
        "M2_ED": {"m0": m0_cols, "rad": sorted(mri_ed + dti_ed), "disc": []},
    }
    return df.reset_index(drop=True), specs


def _fit_and_save(
    df: pd.DataFrame,
    y: np.ndarray,
    spec: dict[str, list[str]],
    task: str,
    est: Any,
    out_path: Path,
) -> dict[str, Any]:
    prep = TierFeaturePreprocessor(
        m0_cols=spec["m0"],
        rad_cols=spec["rad"],
        disc_cols=spec["disc"],
        task=task,
        k_pre=200,
        max_corr=0.90,
    )
    pipe = Pipeline([("prep", prep), ("model", est)])
    assert_pipeline_only(pipe)
    pipe.fit(df, y)
    joblib.dump(pipe, out_path)

    names = pipe.named_steps["prep"].selected_feature_names_
    info: dict[str, Any] = {
        "path": str(out_path),
        "sha256": _sha256(out_path),
        "best_params": pipe.named_steps["model"].best_params_,
        "n_features_retained": len(names),
    }
    if hasattr(pipe.named_steps["model"], "coef_"):
        coefs = pipe.named_steps["model"].coef_
        info["n_nonzero_coefs"] = int(np.sum(np.abs(coefs) > 1e-8))
        order = np.argsort(-np.abs(coefs))[:10]
        info["top10"] = [{"feature": names[i], "coef": round(float(coefs[i]), 5)} for i in order]
    return info


def main() -> None:
    t0 = time.perf_counter()
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    df_os, specs = _load_upenn()
    df_12m = df_os[df_os["mortality_12m"].notna()].reset_index(drop=True)

    y_os = np.where(df_os["event"].to_numpy() == 1.0, df_os["os_days"].to_numpy(), -df_os["os_days"].to_numpy())
    y_12m = df_12m["mortality_12m"].to_numpy(dtype=int)

    frozen: dict[str, Any] = {}

    # 1. M3_clean_ridge (OS + 12m) & M3_clean_xgb (12m)
    frozen["os_M3_clean_ridge"] = _fit_and_save(
        df_os, y_os, specs["M3_clean"], "survival",
        PenalizedCoxEstimator(random_state=42, pen_grid=(0.1, 0.5, 2.0, 10.0), l1_grid=(0.0,)),
        FREEZE_DIR / "frozen_os_M3_clean_ridge.joblib",
    )
    frozen["12m_M3_clean_ridge"] = _fit_and_save(
        df_12m, y_12m, specs["M3_clean"], "binary",
        TunedLogisticEstimator(random_state=42, c_grid=(0.02, 0.1, 0.5, 2.0), l1_grid=(0.0,)),
        FREEZE_DIR / "frozen_12m_M3_clean_ridge.joblib",
    )
    frozen["12m_M3_clean_xgb"] = _fit_and_save(
        df_12m, y_12m, specs["M3_clean"], "binary",
        TunedXGBClassifier(random_state=42),
        FREEZE_DIR / "frozen_12m_M3_clean_xgb.joblib",
    )

    # 2. M4_clean & Compartment Companions (primary families: cox_en for OS, xgb_clf for 12m)
    for name in ("M4_clean", "M1_TC", "M1_ED", "M2_TC", "M2_ED"):
        frozen[f"os_{name}"] = _fit_and_save(
            df_os, y_os, specs[name], "survival",
            PenalizedCoxEstimator(random_state=42),
            FREEZE_DIR / f"frozen_os_{name}.joblib",
        )
        frozen[f"12m_{name}"] = _fit_and_save(
            df_12m, y_12m, specs[name], "binary",
            TunedXGBClassifier(random_state=42),
            FREEZE_DIR / f"frozen_12m_{name}.joblib",
        )

    assert frozen["os_M3_clean_ridge"]["n_nonzero_coefs"] == frozen["os_M3_clean_ridge"]["n_features_retained"]
    assert frozen["12m_M3_clean_ridge"]["n_nonzero_coefs"] == frozen["12m_M3_clean_ridge"]["n_features_retained"]

    manifest = {
        "ucsf_accessed": False,
        "n_upenn_os": int(len(df_os)),
        "n_upenn_12m": int(len(df_12m)),
        "frozen_supplement": frozen,
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = FREEZE_DIR / "phase3a_supplement_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2))
    print(f"Phase 3A Supplement complete in {manifest['wall_clock_sec']}s | ucsf_accessed=False | Saved {len(frozen)} models")
    print("  os_M3_clean_ridge nonzero:", frozen["os_M3_clean_ridge"]["n_nonzero_coefs"], "/", frozen["os_M3_clean_ridge"]["n_features_retained"])
    print("  12m_M3_clean_ridge nonzero:", frozen["12m_M3_clean_ridge"]["n_nonzero_coefs"], "/", frozen["12m_M3_clean_ridge"]["n_features_retained"])


if __name__ == "__main__":
    main()
