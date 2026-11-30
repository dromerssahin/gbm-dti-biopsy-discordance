"""Reusable 3D peritumoral radial shell structural-DTI discordance module (L1_H1).

Deterministic, per-patient computation only (zero cohort-level fitting or leakage).
Compatible with both UPenn-GBM (DTI_TR -> MD = TR/3, label 4 ET) and UCSF-PDGM
(MD directly, label 4 or 3 ET).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.stats import spearmanr, theilslopes
from sklearn.metrics import normalized_mutual_info_score

SHELL_SPECS: tuple[tuple[str, float, float, float], ...] = (
    ("S1", 0.0, 5.0, 2.5),
    ("S2", 5.0, 10.0, 7.5),
    ("S3", 10.0, 15.0, 12.5),
    ("S4", 15.0, float("inf"), 17.5),
)

DISCORDANCE_PAIRS: tuple[tuple[str, str], ...] = (
    ("FLAIR", "MD"),
    ("FLAIR", "FA"),
    ("T2", "MD"),
    ("T2", "FA"),
    ("FLAIR", "RD"),
    ("T2", "RD"),
)

MIN_SHELL_VOXELS = 50
N_QUANTILE_BINS = 16


def detect_et_label(mask_arr: np.ndarray) -> int:
    """Detect Enhancing Tumor label (4 in classic BraTS, 3 in BraTS 2023+)."""
    uniq = set(np.unique(mask_arr).tolist())
    if 4 in uniq:
        return 4
    if 3 in uniq:
        return 3
    raise ValueError(f"Mask lacks Enhancing Tumor label (4 or 3); found labels={sorted(uniq)}")


def harmonize_grid(
    img: sitk.Image,
    ref_img: sitk.Image,
    is_mask: bool = False,
    spacing_tol: float = 1e-3,
) -> tuple[sitk.Image, bool]:
    """Ensure image matches 1x1x1 mm reference grid; resample ONLY if deviating."""
    same_size = img.GetSize() == ref_img.GetSize()
    same_spacing = np.allclose(img.GetSpacing(), ref_img.GetSpacing(), atol=spacing_tol)
    same_origin = np.allclose(img.GetOrigin(), ref_img.GetOrigin(), atol=1e-2)
    same_dir = np.allclose(img.GetDirection(), ref_img.GetDirection(), atol=1e-3)
    iso_1mm = np.allclose(img.GetSpacing(), (1.0, 1.0, 1.0), atol=spacing_tol)

    if same_size and same_spacing and same_origin and same_dir and iso_1mm:
        return img, False

    interp = sitk.sitkNearestNeighbor if is_mask else sitk.sitkBSpline
    default_val = 0 if is_mask else 0.0
    resampled = sitk.Resample(
        img,
        ref_img,
        sitk.Transform(),
        interp,
        default_val,
        img.GetPixelID(),
    )
    return resampled, True


def scale_diffusivity_to_1e3(arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Standardize diffusivity map (MD/AD/RD) to 10^-3 mm^2/s."""
    arr_f = arr.astype(np.float64, copy=False)
    pos = arr_f[np.isfinite(arr_f) & (arr_f > 0)]
    if pos.size == 0:
        return arr_f, 1.0
    med = float(np.median(pos))
    if med < 0.05:
        return arr_f * 1000.0, 1000.0
    return arr_f, 1.0


def verify_tr_consistency(
    md_from_tr: np.ndarray,
    ad: np.ndarray,
    rd: np.ndarray,
    roi_mask: np.ndarray,
) -> float:
    """Compute median relative error between TR/3 and (AD + 2*RD)/3 inside ROI."""
    valid = roi_mask & np.isfinite(md_from_tr) & np.isfinite(ad) & np.isfinite(rd) & (md_from_tr > 0)
    if not np.any(valid):
        return float("nan")
    md_eig = (ad[valid] + 2.0 * rd[valid]) / 3.0
    rel_err = np.abs(md_from_tr[valid] - md_eig) / np.maximum(np.abs(md_from_tr[valid]), 1e-12)
    return float(np.median(rel_err))


def _quantile_nmi(x: np.ndarray, y: np.ndarray, n_bins: int = N_QUANTILE_BINS) -> float:
    """Within-ROI 16-bin equal-frequency quantile discretization + arithmetic NMI."""
    if x.size < n_bins or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    qx = pd.qcut(pd.Series(x).rank(method="first"), q=n_bins, labels=False, duplicates="drop")
    qy = pd.qcut(pd.Series(y).rank(method="first"), q=n_bins, labels=False, duplicates="drop")
    return float(normalized_mutual_info_score(qx, qy, average_method="arithmetic"))


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Voxel-wise Spearman rank correlation guarded against constant inputs."""
    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    rho, _ = spearmanr(x, y)
    return float(rho)


def perturb_et_mask(
    mask_img: sitk.Image,
    et_label: int,
    mode: str,
) -> sitk.Image:
    """Apply 3D morphological +-1 voxel perturbation to ET (label 4/3) for ICC audit."""
    if mode == "original":
        return mask_img
    arr = sitk.GetArrayFromImage(mask_img).copy()
    et_bin = sitk.Cast(mask_img == et_label, sitk.sitkUInt8)
    if mode == "dilate_+1":
        et_pert_img = sitk.BinaryDilate(et_bin, [1, 1, 1])
        et_pert = sitk.GetArrayFromImage(et_pert_img) > 0
        # Expanded ET overwrites adjacent voxels; ED shrinks where ET expanded
        arr[et_pert] = et_label
    elif mode == "erode_-1":
        et_pert_img = sitk.BinaryErode(et_bin, [1, 1, 1])
        et_pert = sitk.GetArrayFromImage(et_pert_img) > 0
        if np.any(et_pert):
            # Eroded outer rim of ET becomes background (excluded from ET)
            eroded_rim = (arr == et_label) & (~et_pert)
            arr[eroded_rim] = 0
    else:
        raise ValueError(f"Unknown perturbation mode: {mode}")

    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(mask_img)
    return out


def compute_patient_radial_discordance(
    patient_id: str,
    vols: dict[str, np.ndarray],
    mask_img: sitk.Image,
    spacing: tuple[float, float, float],
    et_label: int | None = None,
    include_audit_raw: bool = True,
) -> dict[str, Any]:
    """Compute M0 volumes, 3D EDT radial shells, and cross-modality discordance features.

    Parameters
    ----------
    patient_id : str
        Canonical patient identifier.
    vols : dict[str, np.ndarray]
        3D arrays for keys ``FLAIR``, ``T2``, ``MD`` (in 10^-3 mm^2/s), ``FA``,
        ``AD`` (in 10^-3 mm^2/s), ``RD`` (in 10^-3 mm^2/s).
    mask_img : sitk.Image
        Co-registered BraTS segmentation image.
    spacing : tuple[float, float, float]
        Voxel spacing in mm.
    et_label : int | None
        Enhancing tumor label (4 or 3); auto-detected if None.
    include_audit_raw : bool
        Whether to include ``audit_raw__*`` shell intensity anchors.
    """
    mask_arr = sitk.GetArrayFromImage(mask_img)
    if et_label is None:
        et_label = detect_et_label(mask_arr)

    voxel_vol = float(np.prod(spacing))
    ncr_mask = mask_arr == 1
    ed_mask = mask_arr == 2
    et_mask = mask_arr == et_label
    tc_mask = ncr_mask | et_mask

    ncr_vox = int(ncr_mask.sum())
    ed_vox = int(ed_mask.sum())
    et_vox = int(et_mask.sum())
    tc_vox = int(tc_mask.sum())

    row: dict[str, Any] = {
        "patient_id": patient_id,
        "et_label_used": int(et_label),
        "NCR_voxels": ncr_vox,
        "ED_voxels": ed_vox,
        "ET_voxels": et_vox,
        "TC_voxels": tc_vox,
        "NCR_vol_mm3": ncr_vox * voxel_vol,
        "ED_vol_mm3": ed_vox * voxel_vol,
        "ET_vol_mm3": et_vox * voxel_vol,
        "TC_vol_mm3": tc_vox * voxel_vol,
        "ED_to_ET_ratio": (ed_vox / et_vox) if et_vox > 0 else float("nan"),
        "ED_to_TC_ratio": (ed_vox / tc_vox) if tc_vox > 0 else float("nan"),
    }

    # Physical bounds mask for DTI within ED
    fa, md, ad, rd = vols["FA"], vols["MD"], vols["AD"], vols["RD"]
    dti_phys_ok = (
        np.isfinite(fa)
        & np.isfinite(md)
        & np.isfinite(ad)
        & np.isfinite(rd)
        & (fa >= 0.0)
        & (fa <= 1.0)
        & (md > 0.0)
        & (ad > 0.0)
        & (rd > 0.0)
    )
    ed_valid_mask = ed_mask & dti_phys_ok
    ed_valid_vox = int(ed_valid_mask.sum())
    row["ED_valid_dti_voxels"] = ed_valid_vox
    row["ED_invalid_dti_pct"] = (
        100.0 * float(ed_vox - ed_valid_vox) / float(ed_vox) if ed_vox > 0 else float("nan")
    )

    # 3D SignedMaurerDistanceMap from ET outer boundary
    et_bin = sitk.Cast(mask_img == et_label, sitk.sitkUInt8)
    dist_img = sitk.SignedMaurerDistanceMap(
        et_bin, insideIsPositive=False, squaredDistance=False, useImageSpacing=True
    )
    dist_arr = sitk.GetArrayFromImage(dist_img)

    shell_masks: dict[str, np.ndarray] = {}
    for sname, lo, hi, _mid in SHELL_SPECS:
        if np.isinf(hi):
            raw_sh = ed_mask & (dist_arr > lo)
            val_sh = ed_valid_mask & (dist_arr > lo)
        else:
            raw_sh = ed_mask & (dist_arr > lo) & (dist_arr <= hi)
            val_sh = ed_valid_mask & (dist_arr > lo) & (dist_arr <= hi)

        cnt_val = int(val_sh.sum())
        is_valid = int(cnt_val >= MIN_SHELL_VOXELS)
        row[f"{sname}_raw_voxels"] = int(raw_sh.sum())
        row[f"{sname}_voxels"] = cnt_val
        row[f"{sname}_vol_mm3"] = cnt_val * voxel_vol
        row[f"{sname}_valid"] = is_valid
        if sname == "S4":
            row["S4_median_dist_mm"] = float(np.median(dist_arr[val_sh])) if cnt_val > 0 else float("nan")
        shell_masks[sname] = val_sh

    # Cross-modality discordance per shell + radial gradient summaries
    for m1, m2 in DISCORDANCE_PAIRS:
        pair = f"{m1}_{m2}"
        v1_full, v2_full = vols[m1], vols[m2]

        rho_vals: list[float] = []
        nmi_vals: list[float] = []
        mids_valid: list[float] = []

        for sname, _lo, _hi, mid in SHELL_SPECS:
            sh = shell_masks[sname]
            if row[f"{sname}_valid"] == 1:
                x, y = v1_full[sh], v2_full[sh]
                r_val = _spearman_rho(x, y)
                n_val = _quantile_nmi(x, y)
                row[f"{pair}_{sname}_rho"] = r_val
                row[f"{pair}_{sname}_nmi"] = n_val
                if np.isfinite(r_val) and np.isfinite(n_val):
                    rho_vals.append(r_val)
                    nmi_vals.append(n_val)
                    mids_valid.append(mid)
            else:
                row[f"{pair}_{sname}_rho"] = float("nan")
                row[f"{pair}_{sname}_nmi"] = float("nan")

        # Whole-ED non-radial comparator
        if ed_valid_vox >= MIN_SHELL_VOXELS:
            row[f"{pair}_ED_whole_rho"] = _spearman_rho(v1_full[ed_valid_mask], v2_full[ed_valid_mask])
            row[f"{pair}_ED_whole_nmi"] = _quantile_nmi(v1_full[ed_valid_mask], v2_full[ed_valid_mask])
        else:
            row[f"{pair}_ED_whole_rho"] = float("nan")
            row[f"{pair}_ED_whole_nmi"] = float("nan")

        # Gradient summaries across valid shells
        for metric_name, vals in (("rho", rho_vals), ("nmi", nmi_vals)):
            if len(vals) >= 2:
                x_m = np.asarray(mids_valid, dtype=np.float64)
                y_v = np.asarray(vals, dtype=np.float64)
                ols = float(np.polyfit(x_m, y_v, 1)[0])
                ts = float(theilslopes(y_v, x_m)[0])
                sd = float(np.std(y_v, ddof=1))
                iqr = float(np.percentile(y_v, 75) - np.percentile(y_v, 25))
            else:
                ols = ts = sd = iqr = float("nan")

            s1_v = row[f"{pair}_S1_{metric_name}"]
            s3_v = row[f"{pair}_S3_{metric_name}"]
            s4_v = row[f"{pair}_S4_{metric_name}"]
            row[f"{pair}_{metric_name}_ols_slope"] = ols
            row[f"{pair}_{metric_name}_theilsen_slope"] = ts
            row[f"{pair}_{metric_name}_delta_S1_S3"] = (
                float(s1_v - s3_v) if np.isfinite(s1_v) and np.isfinite(s3_v) else float("nan")
            )
            row[f"{pair}_{metric_name}_delta_S1_S4"] = (
                float(s1_v - s4_v) if np.isfinite(s1_v) and np.isfinite(s4_v) else float("nan")
            )
            row[f"{pair}_{metric_name}_shell_sd"] = sd
            row[f"{pair}_{metric_name}_shell_iqr"] = iqr

    if include_audit_raw:
        audit_mods = ("MD", "FA", "RD", "FLAIR", "T2")
        regions = [(sname, shell_masks[sname]) for sname, *_ in SHELL_SPECS] + [
            ("ED_whole", ed_valid_mask)
        ]
        for mod in audit_mods:
            arr_m = vols[mod]
            for rname, rmask in regions:
                if int(rmask.sum()) >= 10:
                    vals_r = arr_m[rmask]
                    row[f"audit_raw__{mod}_{rname}_median"] = float(np.median(vals_r))
                    row[f"audit_raw__{mod}_{rname}_iqr"] = float(
                        np.percentile(vals_r, 75) - np.percentile(vals_r, 25)
                    )
                else:
                    row[f"audit_raw__{mod}_{rname}_median"] = float("nan")
                    row[f"audit_raw__{mod}_{rname}_iqr"] = float("nan")

    return row


def compute_icc_3_1_absolute(matrix: np.ndarray) -> float:
    """Two-way mixed single-measures absolute-agreement ICC(A,1 / 3,1).

    Parameters
    ----------
    matrix : np.ndarray
        Shape (n_subjects, k_raters). Rows with any NaN are dropped.
    """
    valid_rows = ~np.isnan(matrix).any(axis=1)
    x = matrix[valid_rows]
    n, k = x.shape
    if n < 5 or k < 2:
        return float("nan")

    grand_mean = np.mean(x)
    row_means = np.mean(x, axis=1, keepdims=True)
    col_means = np.mean(x, axis=0, keepdims=True)

    ss_total = np.sum((x - grand_mean) ** 2)
    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_err = ss_total - ss_rows - ss_cols

    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))

    denom = msr + (k - 1) * mse + (k / n) * (msc - mse)
    if denom <= 0:
        return float("nan")
    return float((msr - mse) / denom)
