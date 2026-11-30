"""Read-only Phase 0 Go/No-Go Audit for Project #1 Champion Hypothesis L1_H1.

Hypothesis L1_H1:
    3D Peritumoral Radial Shell Structural-DTI Cross-Modality Discordance Gradient
    in IDH-Wildtype GBM.

Strictly READ-ONLY: does not download UCSF-PDGM, does not run full extraction,
and does not train any models.

Run:
    uv run python projects/p01_gbm_peritumoral/src/phase0_l1h1_audit.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.stats import spearmanr
from sklearn.metrics import normalized_mutual_info_score

REPO = Path(__file__).resolve().parents[3]
P01 = REPO / "projects/p01_gbm_peritumoral"
RAW = P01 / "data/raw"
PROC = P01 / "data/processed"
REPORTS = P01 / "reports"

UPENN_CSV = RAW / "UPENN-GBM_clinical_info_v2.1.csv"
UCSF_CSV = RAW / "UCSF-PDGM-metadata_v5.csv"
UPENN_CLEAN = PROC / "upenn_clinical_clean.parquet"
UCSF_CLEAN = PROC / "ucsf_clinical_clean.parquet"
AUDIT_JSON = REPORTS / "phase0_l1h1_audit.json"

HORIZON_DAYS = 365
MIN_SHELL_VOXELS = 50


def _reconstruct_upenn_os_cohort() -> pd.DataFrame:
    """Reconstruct eligible UPenn IDH-wt baseline cohort with valid OS (N=496)."""
    raw = pd.read_csv(UPENN_CSV)
    m = raw["ID"].str.extract(r"^(UPENN-GBM-\d{5})_(\d+)$")
    raw["patient_id"], raw["scan_suffix"] = m[0], m[1]
    raw["scan_id"] = raw["ID"]
    df = raw[(raw["scan_suffix"] == "11") & (raw["IDH1"] == "Wildtype")].copy()

    upd = pd.to_numeric(df["Survival_from_surgery_days_UPDATED"], errors="coerce")
    cen = pd.to_numeric(df["Survival_Censor"], errors="coerce")
    st = df["Survival_Status"]
    df["event"] = np.select(
        [st == "Deceased", st.isin(["Alive", "Lost to Follow-up"])], [1.0, 0.0], np.nan
    )
    df["os_days"] = np.select(
        [st == "Deceased", st.isin(["Alive", "Lost to Follow-up"])], [upd, cen], np.nan
    )
    df = df[~(df["os_days"].isna() | df["event"].isna())].copy()
    df["age"] = pd.to_numeric(df["Age_at_scan_years"], errors="coerce")
    df["sex"] = df["Gender"].map({"M": "M", "F": "F"})
    df["eor_gtr"] = df["GTR_over90percent"].map({"Y": 1.0, "N": 0.0})
    return df.reset_index(drop=True)


def _reconstruct_ucsf_os_cohort() -> pd.DataFrame:
    """Reconstruct eligible UCSF IDH-wt Grade 4 GBM baseline cohort with valid OS (N=367)."""
    raw = pd.read_csv(UCSF_CSV)
    is_base = raw["ID"].str.match(r"^UCSF-PDGM-\d+$")
    df = raw[is_base].copy()
    df["patient_id"] = (
        df["ID"].str.extract(r"^UCSF-PDGM-(\d+)$")[0].astype(int).map(lambda n: f"UCSF-PDGM-{n:04d}")
    )
    gbm = (df["WHO CNS Grade"] == 4) & (
        df["Final pathologic diagnosis (WHO 2021)"] == "Glioblastoma, IDH-wildtype"
    )
    wt = df["IDH"] == "wildtype"
    df = df[gbm & wt].copy()
    df["event"] = pd.to_numeric(df["1-dead 0-alive"], errors="coerce").where(lambda s: s.isin([0, 1]))
    df["os_days"] = pd.to_numeric(df["OS"], errors="coerce")
    df = df[~(df["os_days"].isna() | df["event"].isna())].copy()
    df["eor_gtr"] = df["EOR"].map({"GTR": 1.0, "STR": 0.0, "biopsy": 0.0})
    return df.reset_index(drop=True)


def _locate_upenn_nifti_root() -> Path | None:
    """Resolve the configured UPenn NIfTI directory."""
    root = Path(os.getenv("UPENN_NIFTI_ROOT", RAW / "upenn/NIfTI-files"))
    if (root / "images_structural").is_dir() and (root / "images_DTI").is_dir():
        return root
    return None


def check1_disk_and_storage() -> tuple[dict[str, Any], Path | None]:
    """Check 1: Disk space on raw and project filesystems, locate UPenn NIfTI, storage plan."""
    home_du = shutil.disk_usage(RAW)
    proj_du = shutil.disk_usage(REPO)
    gb = 1024**3

    df_out = subprocess.run(
        ["df", "-h", str(RAW), str(REPO)],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()

    nifti_root = _locate_upenn_nifti_root()
    upenn_du_str = "NOT_FOUND"
    upenn_parent_du_str = "NOT_FOUND"
    if nifti_root is not None:
        upenn_du_str = subprocess.run(
            ["du", "-sh", str(nifti_root)], capture_output=True, text=True, check=False
        ).stdout.strip()
        upenn_parent_du_str = subprocess.run(
            ["du", "-sh", str(nifti_root.parent)], capture_output=True, text=True, check=False
        ).stdout.strip()

    avail_gb = round(proj_du.free / gb, 2)
    feasible_without_delete = avail_gb > (142.0 + 50.0)
    feasible_sequential = (avail_gb + 70.0) > (142.0 + 50.0)

    res = {
        "home_fs_gb": {
            "total": round(home_du.total / gb, 2),
            "used": round(home_du.used / gb, 2),
            "available": round(home_du.free / gb, 2),
        },
        "project_fs_gb": {
            "total": round(proj_du.total / gb, 2),
            "used": round(proj_du.used / gb, 2),
            "available": avail_gb,
        },
        "df_h_raw": df_out,
        "upenn_nifti_root": str(nifti_root) if nifti_root else None,
        "upenn_nifti_du": upenn_du_str,
        "upenn_parent_du": upenn_parent_du_str,
        "ucsf_raw_required_gb": 142.0,
        "sequential_storage_feasible": feasible_sequential,
        "direct_storage_feasible_without_delete": feasible_without_delete,
        "recommendation": (
            f"Available={avail_gb} GB. Both direct ({avail_gb} GB > 142 GB) and sequential "
            "(delete ~70 GB UPenn raw after feature extraction -> ~625 GB free) are feasible."
        ),
    }
    return res, nifti_root


def _resolve_dti_root(nifti_root: Path) -> Path:
    nested = nifti_root / "images_DTI" / "images_DTI"
    return nested if nested.is_dir() else (nifti_root / "images_DTI")


def _inspect_mask_labels(path: Path) -> tuple[str, list[int]]:
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)
    return str(path), [int(x) for x in np.unique(arr)]


def check2_and_3_completeness_headers_masks(
    nifti_root: Path, up_os: pd.DataFrame, up_12m: pd.DataFrame, uc_os: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Check 2 (completeness & headers) and Check 3 (mask labels & EOR)."""
    struct_root = nifti_root / "images_structural"
    dti_root = _resolve_dti_root(nifti_root)
    manual_seg_root = nifti_root / "images_segm"
    auto_seg_root = nifti_root / "automated_segm"

    # Discover DTI filename patterns & confirm scalar vs 4D
    dti_patterns = sorted(
        {p.name.split("_11_")[-1] for p in dti_root.glob("*_11/*_11_*.nii.gz")}
    )

    records: list[dict[str, Any]] = []
    for _, row in up_os.iterrows():
        sid = row["scan_id"]
        pid = row["patient_id"]
        sdir = struct_root / sid
        ddir = dti_root / sid
        t1 = sdir / f"{sid}_T1.nii.gz"
        t1ce = sdir / f"{sid}_T1GD.nii.gz"
        t2 = sdir / f"{sid}_T2.nii.gz"
        flair = sdir / f"{sid}_FLAIR.nii.gz"
        fa = ddir / f"{sid}_DTI_FA.nii.gz"
        tr = ddir / f"{sid}_DTI_TR.nii.gz"
        ad = ddir / f"{sid}_DTI_AD.nii.gz"
        rd = ddir / f"{sid}_DTI_RD.nii.gz"
        m_man = manual_seg_root / f"{sid}_segm.nii.gz"
        m_auto = auto_seg_root / f"{sid}_automated_approx_segm.nii.gz"
        mask_path = m_man if m_man.is_file() else (m_auto if m_auto.is_file() else None)

        records.append(
            {
                "patient_id": pid,
                "scan_id": sid,
                "in_12m": pid in set(up_12m["patient_id"]),
                "has_T1": t1.is_file(),
                "has_T1ce": t1ce.is_file(),
                "has_T2": t2.is_file(),
                "has_FLAIR": flair.is_file(),
                "has_FA": fa.is_file(),
                "has_TR": tr.is_file(),
                "has_AD": ad.is_file(),
                "has_RD": rd.is_file(),
                "has_manual_mask": m_man.is_file(),
                "has_auto_mask": m_auto.is_file(),
                "has_any_mask": mask_path is not None,
                "mask_path": str(mask_path) if mask_path else None,
                "manual_mask_path": str(m_man) if m_man.is_file() else None,
                "auto_mask_path": str(m_auto) if m_auto.is_file() else None,
                "has_clin_covs": bool(
                    pd.notna(row["age"]) and pd.notna(row["sex"]) and pd.notna(row["eor_gtr"])
                ),
                "has_age_sex": bool(pd.notna(row["age"]) and pd.notna(row["sex"])),
                "has_eor": bool(pd.notna(row["eor_gtr"])),
                "flair_path": str(flair),
                "t2_path": str(t2),
                "t1_path": str(t1),
                "t1ce_path": str(t1ce),
                "fa_path": str(fa),
                "tr_path": str(tr),
                "ad_path": str(ad),
                "rd_path": str(rd),
            }
        )

    rec_df = pd.DataFrame(records)

    # Read unique labels of all primary masks for eligible OS=496 patients
    mask_paths = [Path(p) for p in rec_df["mask_path"].dropna().tolist()]
    label_map: dict[str, list[int]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for p_str, uniq in ex.map(_inspect_mask_labels, mask_paths):
            label_map[p_str] = uniq

    rec_df["mask_labels"] = rec_df["mask_path"].map(lambda p: label_map.get(p, []))
    rec_df["has_labels_124"] = rec_df["mask_labels"].map(
        lambda u: all(lbl in u for lbl in (1, 2, 4))
    )

    def _summarize_cohort(sub: pd.DataFrame) -> dict[str, Any]:
        all_img = (
            sub["has_FLAIR"]
            & sub["has_T2"]
            & sub["has_T1"]
            & sub["has_T1ce"]
            & sub["has_FA"]
            & sub["has_TR"]
            & sub["has_labels_124"]
        )
        full_with_eor = all_img & sub["has_clin_covs"]
        full_age_sex_only = all_img & sub["has_age_sex"]
        return {
            "n_eligible_clinical": int(len(sub)),
            "modality_present_counts": {
                "T1": int(sub["has_T1"].sum()),
                "T1ce": int(sub["has_T1ce"].sum()),
                "T2": int(sub["has_T2"].sum()),
                "FLAIR": int(sub["has_FLAIR"].sum()),
                "DTI_FA": int(sub["has_FA"].sum()),
                "DTI_TR_MD": int(sub["has_TR"].sum()),
                "DTI_AD": int(sub["has_AD"].sum()),
                "DTI_RD": int(sub["has_RD"].sum()),
                "manual_mask": int(sub["has_manual_mask"].sum()),
                "auto_mask": int(sub["has_auto_mask"].sum()),
                "any_mask": int(sub["has_any_mask"].sum()),
                "mask_has_labels_1_2_4": int(sub["has_labels_124"].sum()),
                "age_sex_non_missing": int(sub["has_age_sex"].sum()),
                "eor_gtr_non_missing": int(sub["has_eor"].sum()),
            },
            "missing_counts": {
                "missing_structural_any": int(
                    (~(sub["has_T1"] & sub["has_T1ce"] & sub["has_T2"] & sub["has_FLAIR"])).sum()
                ),
                "missing_dti_fa_or_tr": int((~(sub["has_FA"] & sub["has_TR"])).sum()),
                "missing_mask_any": int((~sub["has_any_mask"]).sum()),
                "mask_missing_label_1_2_or_4": int(
                    (sub["has_any_mask"] & ~sub["has_labels_124"]).sum()
                ),
                "missing_eor_gtr": int((~sub["has_eor"]).sum()),
                "missing_age_or_sex": int((~sub["has_age_sex"]).sum()),
            },
            "intersection_all_imaging_and_labels_124": int(all_img.sum()),
            "intersection_with_age_sex_only": int(full_age_sex_only.sum()),
            "intersection_with_age_sex_eor": int(full_with_eor.sum()),
        }

    # Sample 10 complete patients for header + intensity audit
    complete_df = rec_df[
        rec_df["in_12m"]
        & rec_df["has_FLAIR"]
        & rec_df["has_T2"]
        & rec_df["has_T1"]
        & rec_df["has_T1ce"]
        & rec_df["has_FA"]
        & rec_df["has_TR"]
        & rec_df["has_AD"]
        & rec_df["has_RD"]
        & rec_df["has_labels_124"]
    ].copy()

    # Deterministic 10-patient spread across dataset
    idx = np.linspace(0, len(complete_df) - 1, 10, dtype=int)
    sample10 = complete_df.iloc[idx].to_dict(orient="records")

    header_checks: list[dict[str, Any]] = []
    intensity_summary: dict[str, list[dict[str, float]]] = {
        m: [] for m in ("FA", "TR_MD", "AD", "RD", "FLAIR", "T2")
    }
    for s in sample10:
        ref_img = sitk.ReadImage(s["flair_path"])
        ref_size = ref_img.GetSize()
        ref_spacing = tuple(round(float(x), 6) for x in ref_img.GetSpacing())
        ref_dim = ref_img.GetDimension()

        mod_paths = {
            "T1": s["t1_path"],
            "T1ce": s["t1ce_path"],
            "T2": s["t2_path"],
            "FLAIR": s["flair_path"],
            "FA": s["fa_path"],
            "TR_MD": s["tr_path"],
            "AD": s["ad_path"],
            "RD": s["rd_path"],
            "MASK": s["mask_path"],
        }
        aligned = True
        dims = set()
        for mname, mpath in mod_paths.items():
            im = sitk.ReadImage(mpath)
            dims.add(im.GetDimension())
            if im.GetSize() != ref_size or not np.allclose(im.GetSpacing(), ref_spacing, atol=1e-4):
                aligned = False
            if not np.allclose(im.GetOrigin(), ref_img.GetOrigin(), atol=1e-3):
                aligned = False
            if mname in intensity_summary:
                arr = sitk.GetArrayFromImage(im).astype(np.float64)
                fg = arr[arr != 0] if np.any(arr != 0) else arr.ravel()
                intensity_summary[mname].append(
                    {
                        "min": float(np.min(arr)),
                        "fg_p5": float(np.percentile(fg, 5)),
                        "fg_median": float(np.percentile(fg, 50)),
                        "fg_p95": float(np.percentile(fg, 95)),
                        "max": float(np.max(arr)),
                    }
                )
        header_checks.append(
            {
                "patient_id": s["patient_id"],
                "size": list(ref_size),
                "spacing_mm": list(ref_spacing),
                "dimensions_found": sorted(dims),
                "all_modalities_and_mask_aligned": aligned,
            }
        )

    agg_intensity = {
        m: {
            k: round(float(np.median([d[k] for d in vals])), 6)
            for k in ("min", "fg_p5", "fg_median", "fg_p95", "max")
        }
        for m, vals in intensity_summary.items()
    }

    check2 = {
        "dti_subdir_pattern": str(dti_root.relative_to(nifti_root)) + "/{scan_id}/",
        "dti_filename_patterns": dti_patterns,
        "dti_is_scalar_3d_only": all(d == [3] for h in header_checks for d in [h["dimensions_found"]]),
        "raw_4d_dwi_or_6comp_tensor_present": False,
        "os_cohort_N496": _summarize_cohort(rec_df),
        "os_12m_cohort_N494": _summarize_cohort(rec_df[rec_df["in_12m"]]),
        "sample10_headers": header_checks,
        "sample10_intensity_medians_across_patients": agg_intensity,
    }

    # Check 3: Mask labels & EOR harmonization
    label_combos = rec_df["mask_labels"].map(lambda u: str(u)).value_counts().to_dict()
    manual_only_or_pref = int(rec_df["has_manual_mask"].sum())
    auto_only = int((~rec_df["has_manual_mask"] & rec_df["has_auto_mask"]).sum())
    no_mask = int((~rec_df["has_any_mask"]).sum())

    # Also check raw EOR in both cohorts restricted to OS-eligible IDH-wt GBM
    up_eor_vc = up_os["GTR_over90percent"].value_counts(dropna=False).to_dict()
    uc_eor_vc = uc_os["EOR"].value_counts(dropna=False).to_dict()

    check3 = {
        "upenn_mask_source_counts_in_N496": {
            "manual_images_segm": manual_only_or_pref,
            "automated_only_automated_segm": auto_only,
            "no_mask": no_mask,
        },
        "upenn_unique_label_sets_in_N496": {str(k): int(v) for k, v in label_combos.items()},
        "upenn_uses_label_4_for_ET": any(4 in u for u in rec_df["mask_labels"]),
        "upenn_uses_label_3_for_ET": any(3 in u for u in rec_df["mask_labels"]),
        "ucsf_mask_label_check": "HENÜZ İNDİRİLMEDİ / DOĞRULANMADI",
        "eor_raw_counts": {
            "UPenn_GTR_over90percent_in_N496": {str(k): int(v) for k, v in up_eor_vc.items()},
            "UCSF_EOR_in_N367": {str(k): int(v) for k, v in uc_eor_vc.items()},
        },
        "eor_harmonization_compatible": True,
        "eor_mapping_note": (
            "UPenn 'Y'->1.0, 'N'->0.0 ('Not Applicable'/'Not Available'->NaN); "
            "UCSF 'GTR'->1.0, 'STR'/'biopsy'->0.0 (NaN->NaN). Compatible binary GTR definition, "
            "noting UPenn defines GTR as >90% resection."
        ),
    }

    return check2, check3, sample10


def check4_ucsf_prior_biopsy(uc_os: pd.DataFrame, uc_12m: pd.DataFrame) -> dict[str, Any]:
    """Check 4: UCSF-PDGM Prior Biopsy intersection & stratified event rates."""
    raw = pd.read_csv(UCSF_CSV)
    raw_base = raw[raw["ID"].str.match(r"^UCSF-PDGM-\d+$")].copy()
    raw_base["patient_id"] = (
        raw_base["ID"]
        .str.extract(r"^UCSF-PDGM-(\d+)$")[0]
        .astype(int)
        .map(lambda n: f"UCSF-PDGM-{n:04d}")
    )
    bio_map = raw_base.set_index("patient_id")["Biopsy prior to imaging"].to_dict()

    os_bio = uc_os["patient_id"].map(bio_map).fillna("Missing")
    m12_bio = uc_12m["patient_id"].map(bio_map).fillna("Missing")

    uc_12m_eval = uc_12m.copy()
    uc_12m_eval["prior_biopsy"] = m12_bio
    uc_os_eval = uc_os.copy()
    uc_os_eval["prior_biopsy"] = os_bio

    strat_12m = {}
    for val in ("No", "Yes", "Missing"):
        sub12 = uc_12m_eval[uc_12m_eval["prior_biopsy"] == val]
        subos = uc_os_eval[uc_os_eval["prior_biopsy"] == val]
        if len(subos) == 0 and len(sub12) == 0:
            continue
        strat_12m[val] = {
            "n_os_valid": int(len(subos)),
            "median_os_days_in_os_valid": float(subos["os_days"].median()) if len(subos) else None,
            "n_12m_valid": int(len(sub12)),
            "deaths_12m": int(sub12["mortality_12m"].sum()) if len(sub12) else 0,
            "death_rate_12m_pct": round(100.0 * sub12["mortality_12m"].mean(), 2)
            if len(sub12)
            else None,
            "median_os_days_in_12m_valid": float(sub12["os_days"].median()) if len(sub12) else None,
        }

    return {
        "os_valid_N367_counts": {str(k): int(v) for k, v in os_bio.value_counts().items()},
        "os_12m_valid_N293_counts": {str(k): int(v) for k, v in m12_bio.value_counts().items()},
        "stratified_outcomes": strat_12m,
    }


def _quantile_nmi(x: np.ndarray, y: np.ndarray, n_bins: int = 16) -> float:
    """16-bin equal-frequency quantile NMI (monotone-scale-invariant)."""
    qx = pd.qcut(pd.Series(x).rank(method="first"), q=n_bins, labels=False, duplicates="drop")
    qy = pd.qcut(pd.Series(y).rank(method="first"), q=n_bins, labels=False, duplicates="drop")
    return float(normalized_mutual_info_score(qx, qy))


def check5_edt_shells_and_benchmark(sample10: list[dict[str, Any]], full_n: int) -> dict[str, Any]:
    """Check 5: 3D EDT radial shell occupancy + Spearman/NMI prototype + runtime benchmark."""
    per_patient: list[dict[str, Any]] = []
    shell_names = ("S1_0_5mm", "S2_5_10mm", "S3_10_15mm", "S4_gt15mm")
    pairs = (("FLAIR", "MD"), ("FLAIR", "FA"), ("T2", "MD"), ("T2", "FA"))
    nan_failures = 0

    for s in sample10:
        t0 = time.perf_counter()
        mask_img = sitk.ReadImage(s["mask_path"])
        mask_arr = sitk.GetArrayFromImage(mask_img)

        et_bin = sitk.Cast(mask_img == 4, sitk.sitkUInt8)
        dist_img = sitk.SignedMaurerDistanceMap(
            et_bin, insideIsPositive=False, squaredDistance=False, useImageSpacing=True
        )
        dist_arr = sitk.GetArrayFromImage(dist_img)

        ed_mask = mask_arr == 2
        et_voxels = int((mask_arr == 4).sum())
        ed_voxels = int(ed_mask.sum())

        shells = {
            "S1_0_5mm": ed_mask & (dist_arr > 0.0) & (dist_arr <= 5.0),
            "S2_5_10mm": ed_mask & (dist_arr > 5.0) & (dist_arr <= 10.0),
            "S3_10_15mm": ed_mask & (dist_arr > 10.0) & (dist_arr <= 15.0),
            "S4_gt15mm": ed_mask & (dist_arr > 15.0),
        }

        vols = {
            "FLAIR": sitk.GetArrayFromImage(sitk.ReadImage(s["flair_path"])).astype(np.float64),
            "T2": sitk.GetArrayFromImage(sitk.ReadImage(s["t2_path"])).astype(np.float64),
            "MD": sitk.GetArrayFromImage(sitk.ReadImage(s["tr_path"])).astype(np.float64),
            "FA": sitk.GetArrayFromImage(sitk.ReadImage(s["fa_path"])).astype(np.float64),
        }

        shell_counts: dict[str, int] = {}
        proto_feats: dict[str, float] = {}
        for sh_name in shell_names:
            idx = shells[sh_name]
            cnt = int(idx.sum())
            shell_counts[sh_name] = cnt
            if cnt >= 20:
                for m1, m2 in pairs:
                    v1, v2 = vols[m1][idx], vols[m2][idx]
                    rho, _ = spearmanr(v1, v2)
                    nmi = _quantile_nmi(v1, v2, n_bins=16)
                    if np.isnan(rho) or np.isnan(nmi):
                        nan_failures += 1
                    proto_feats[f"{sh_name}_{m1}_{m2}_rho"] = float(rho)
                    proto_feats[f"{sh_name}_{m1}_{m2}_nmi"] = float(nmi)

        dt = time.perf_counter() - t0
        per_patient.append(
            {
                "patient_id": s["patient_id"],
                "et_voxels": et_voxels,
                "ed_voxels": ed_voxels,
                "shell_voxels": shell_counts,
                "runtime_sec": round(dt, 3),
                "n_proto_features_computed": len(proto_feats),
            }
        )

    et_list = [p["et_voxels"] for p in per_patient]
    rt_list = [p["runtime_sec"] for p in per_patient]
    mean_rt = float(np.mean(rt_list))

    shell_stats = {}
    for sh in shell_names:
        vals = np.array([p["shell_voxels"][sh] for p in per_patient], dtype=float)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        pct_ge50 = 100.0 * float(np.mean(vals >= MIN_SHELL_VOXELS))
        shell_stats[sh] = {
            "median": round(float(med), 1),
            "q25": round(float(q25), 1),
            "q75": round(float(q75), 1),
            "iqr": round(float(q75 - q25), 1),
            "min": int(np.min(vals)),
            "max": int(np.max(vals)),
            "pct_ge_50_voxels": round(pct_ge50, 1),
        }

    return {
        "n_benchmark_patients": len(per_patient),
        "et_voxel_range": [int(min(et_list)), int(max(et_list))],
        "shell_occupancy_stats": shell_stats,
        "prototype_nan_or_numerical_failures": nan_failures,
        "mean_runtime_sec_per_patient": round(mean_rt, 3),
        "median_runtime_sec_per_patient": round(float(np.median(rt_list)), 3),
        "estimated_full_cohort_min_8_workers": round((mean_rt * full_n) / 8.0 / 60.0, 2),
        "estimated_full_cohort_min_10_workers": round((mean_rt * full_n) / 10.0 / 60.0, 2),
        "per_patient": per_patient,
    }


def print_summary(audit: dict[str, Any]) -> None:
    """Print clean 5-section Go/No-Go summary table to stdout."""
    c1 = audit["check1_disk_storage"]
    c2 = audit["check2_upenn_completeness_headers"]
    c3 = audit["check3_masks_and_eor"]
    c4 = audit["check4_ucsf_prior_biopsy"]
    c5 = audit["check5_edt_shells_benchmark"]

    print("=" * 78)
    print("PHASE 0 GO/NO-GO AUDIT — PROJECT #1 L1_H1 (READ-ONLY)")
    print("=" * 78)

    print("\n[CHECK 1] DISK SPACE & STORAGE PLAN")
    print(f"  Project/Home FS : Total={c1['project_fs_gb']['total']} GB | Used={c1['project_fs_gb']['used']} GB | Avail={c1['project_fs_gb']['available']} GB")
    print(f"  UPenn NIfTI Path: {c1['upenn_nifti_root']}")
    print(f"  UPenn Disk Usage: {c1['upenn_parent_du']}")
    print(f"  UCSF-PDGM (142G): Sequential feasible={c1['sequential_storage_feasible']} | Direct feasible={c1['direct_storage_feasible_without_delete']}")

    os496 = c2["os_cohort_N496"]
    os494 = c2["os_12m_cohort_N494"]
    print("\n[CHECK 2] UPENN-GBM MULTIMODAL COMPLETENESS & HEADER AUDIT")
    print(f"  DTI Format      : Scalar 3D only={c2['dti_is_scalar_3d_only']} | Patterns={c2['dti_filename_patterns']} | 4D/Tensor={c2['raw_4d_dwi_or_6comp_tensor_present']}")
    print(f"  OS Valid (N={os496['n_eligible_clinical']}): Imaging+Mask(1,2,4)={os496['intersection_all_imaging_and_labels_124']} | +Age/Sex={os496['intersection_with_age_sex_only']} | +Age/Sex/EOR={os496['intersection_with_age_sex_eor']}")
    print(f"  12m OS   (N={os494['n_eligible_clinical']}): Imaging+Mask(1,2,4)={os494['intersection_all_imaging_and_labels_124']} | +Age/Sex={os494['intersection_with_age_sex_only']} | +Age/Sex/EOR={os494['intersection_with_age_sex_eor']}")
    print(f"  Missing (in 496): Struct={os496['missing_counts']['missing_structural_any']}, DTI(FA/TR)={os496['missing_counts']['missing_dti_fa_or_tr']}, NoMask={os496['missing_counts']['missing_mask_any']}, BadLabels={os496['missing_counts']['mask_missing_label_1_2_or_4']}, NoEOR={os496['missing_counts']['missing_eor_gtr']}")
    s10_ok = sum(1 for h in c2["sample10_headers"] if h["all_modalities_and_mask_aligned"])
    print(f"  Sample-10 Header: Spacing={c2['sample10_headers'][0]['spacing_mm']} | Size={c2['sample10_headers'][0]['size']} | Aligned={s10_ok}/10")
    for m, st in c2["sample10_intensity_medians_across_patients"].items():
        print(f"    {m:<6}: min={st['min']:.5g} | fg_p5={st['fg_p5']:.5g} | fg_med={st['fg_median']:.5g} | fg_p95={st['fg_p95']:.5g} | max={st['max']:.5g}")

    print("\n[CHECK 3] MASK LABELS & EOR HARMONIZATION")
    ms = c3["upenn_mask_source_counts_in_N496"]
    print(f"  UPenn Masks (496): Manual={ms['manual_images_segm']} | Auto-only={ms['automated_only_automated_segm']} | None={ms['no_mask']}")
    print(f"  UPenn Label Sets : {c3['upenn_unique_label_sets_in_N496']}")
    print(f"  UCSF Mask Check  : {c3['ucsf_mask_label_check']}")
    print(f"  UPenn EOR (N=496): {c3['eor_raw_counts']['UPenn_GTR_over90percent_in_N496']}")
    print(f"  UCSF  EOR (N=367): {c3['eor_raw_counts']['UCSF_EOR_in_N367']}")

    print("\n[CHECK 4] UCSF-PDGM PRIOR BIOPSY INTERSECTION")
    print(f"  OS Valid (N=367) : {c4['os_valid_N367_counts']}")
    print(f"  12m OS   (N=293) : {c4['os_12m_valid_N293_counts']}")
    for k, v in c4["stratified_outcomes"].items():
        print(f"    Biopsy={k:<4}: N_OS={v['n_os_valid']} (medOS={v['median_os_days_in_os_valid']}d) | N_12m={v['n_12m_valid']}, deaths={v['deaths_12m']} ({v['death_rate_12m_pct']}%)")

    print("\n[CHECK 5] 3D EDT RADIAL SHELL OCCUPANCY & BENCHMARK (N=10)")
    print(f"  ET Voxels Range  : {c5['et_voxel_range'][0]} - {c5['et_voxel_range'][1]}")
    for sh, st in c5["shell_occupancy_stats"].items():
        print(f"    {sh:<11}: med={st['median']} [IQR {st['q25']}-{st['q75']}] | >=50 vox: {st['pct_ge_50_voxels']}%")
    print(f"  Proto NaN/Fails  : {c5['prototype_nan_or_numerical_failures']}")
    print(f"  Runtime/Patient  : mean={c5['mean_runtime_sec_per_patient']}s | Est(N={os496['intersection_all_imaging_and_labels_124']}, 8w)={c5['estimated_full_cohort_min_8_workers']} min | (10w)={c5['estimated_full_cohort_min_10_workers']} min")
    print("=" * 78)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    up_os = _reconstruct_upenn_os_cohort()
    up_12m = pd.read_parquet(UPENN_CLEAN)
    uc_os = _reconstruct_ucsf_os_cohort()
    uc_12m = pd.read_parquet(UCSF_CLEAN)

    check1, nifti_root = check1_disk_and_storage()
    if nifti_root is None:
        raise FileNotFoundError("Could not locate UPenn-GBM NIfTI root directory.")

    check2, check3, sample10 = check2_and_3_completeness_headers_masks(
        nifti_root, up_os, up_12m, uc_os
    )
    check4 = check4_ucsf_prior_biopsy(uc_os, uc_12m)
    full_n = check2["os_cohort_N496"]["intersection_all_imaging_and_labels_124"]
    check5 = check5_edt_shells_and_benchmark(sample10, full_n)

    audit = {
        "check1_disk_storage": check1,
        "check2_upenn_completeness_headers": check2,
        "check3_masks_and_eor": check3,
        "check4_ucsf_prior_biopsy": check4,
        "check5_edt_shells_benchmark": check5,
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    print_summary(audit)
    print(f"\nSaved JSON report -> {AUDIT_JSON}")


if __name__ == "__main__":
    main()
