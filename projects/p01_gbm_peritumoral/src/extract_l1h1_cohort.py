"""Cohort-agnostic L1_H1 extraction CLI (3D radial discordance + IBSI radiomics + ICC).

Supports UPenn-GBM and UCSF-PDGM with zero cohort-level fitting during extraction,
crash-safe checkpointing every 15 patients, and 8-worker ProcessPoolExecutor.

Run:
    uv run python projects/p01_gbm_peritumoral/src/extract_l1h1_cohort.py \
        --cohort upenn \
        --nifti-dir projects/p01_gbm_peritumoral/data/raw/upenn/NIfTI-files \
        --clinical-parquet projects/p01_gbm_peritumoral/data/processed/upenn_clinical_clean.parquet \
        --output-dir projects/p01_gbm_peritumoral/data/processed \
        --workers 8 \
        --run-icc-audit
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from core.radial_discordance import (  # noqa: E402
    compute_icc_3_1_absolute,
    compute_patient_radial_discordance,
    detect_et_label,
    harmonize_grid,
    perturb_et_mask,
    scale_diffusivity_to_1e3,
    verify_tr_consistency,
)

# Silence verbose PyRadiomics per-call logs
logging.getLogger("radiomics").setLevel(logging.ERROR)

CFG_MRI = REPO / "configs/ibsi_mri_params.yaml"
CFG_FA = REPO / "configs/ibsi_dti_fa_params.yaml"
CFG_DIFF = REPO / "configs/ibsi_dti_diff_params.yaml"

_WORKER_EXTRACTORS: dict[str, featureextractor.RadiomicsFeatureExtractor] = {}


def _init_worker() -> None:
    """Initialize PyRadiomics extractors once per worker process."""
    global _WORKER_EXTRACTORS
    _WORKER_EXTRACTORS = {
        "mri": featureextractor.RadiomicsFeatureExtractor(str(CFG_MRI)),
        "fa": featureextractor.RadiomicsFeatureExtractor(str(CFG_FA)),
        "diff": featureextractor.RadiomicsFeatureExtractor(str(CFG_DIFF)),
    }


def _discover_upenn_cases(nifti_dir: Path, clin_df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Map eligible UPenn baseline (_11) scans to structural, DTI, and mask files."""
    struct_root = nifti_dir / "images_structural"
    dti_nested = nifti_dir / "images_DTI" / "images_DTI"
    dti_root = dti_nested if dti_nested.is_dir() else (nifti_dir / "images_DTI")
    man_root = nifti_dir / "images_segm"
    auto_root = nifti_dir / "automated_segm"

    cases: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []

    for _, row in clin_df.iterrows():
        pid = str(row["patient_id"])
        sid = str(row["scan_id"]) if "scan_id" in row else f"{pid}_11"
        sdir = struct_root / sid
        ddir = dti_root / sid

        paths = {
            "T1": sdir / f"{sid}_T1.nii.gz",
            "T1ce": sdir / f"{sid}_T1GD.nii.gz",
            "T2": sdir / f"{sid}_T2.nii.gz",
            "FLAIR": sdir / f"{sid}_FLAIR.nii.gz",
            "FA": ddir / f"{sid}_DTI_FA.nii.gz",
            "TR": ddir / f"{sid}_DTI_TR.nii.gz",
            "AD": ddir / f"{sid}_DTI_AD.nii.gz",
            "RD": ddir / f"{sid}_DTI_RD.nii.gz",
        }
        missing = [k for k, p in paths.items() if not p.is_file()]
        if missing:
            excluded.append({"patient_id": pid, "reason": f"missing_modalities:{','.join(missing)}"})
            continue

        m_man = man_root / f"{sid}_segm.nii.gz"
        m_auto = auto_root / f"{sid}_automated_approx_segm.nii.gz"
        if m_man.is_file():
            mask_path, mask_src = m_man, "manual"
        elif m_auto.is_file():
            mask_path, mask_src = m_auto, "automated"
        else:
            excluded.append({"patient_id": pid, "reason": "missing_mask"})
            continue

        cases.append(
            {
                "patient_id": pid,
                "scan_id": sid,
                "cohort": "UPenn-GBM",
                "paths": {k: str(v) for k, v in paths.items()},
                "mask_path": str(mask_path),
                "mask_source": mask_src,
                "manual_mask_path": str(m_man) if m_man.is_file() else None,
                "auto_mask_path": str(m_auto) if m_auto.is_file() else None,
            }
        )
    return cases, excluded


def _discover_ucsf_cases(nifti_dir: Path, clin_df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Map eligible UCSF-PDGM scans to structural, DTI, and mask files."""
    cases: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []

    def _find_one(sdir: Path, pats: tuple[str, ...]) -> Path | None:
        for pat in pats:
            hits = sorted(sdir.glob(pat))
            if hits:
                return hits[0]
        return None

    for _, row in clin_df.iterrows():
        pid = str(row["patient_id"])
        sdir = next((d for d in (nifti_dir / f"{pid}_nifti", nifti_dir / pid) if d.is_dir()), None)
        if sdir is None:
            excluded.append({"patient_id": pid, "reason": "missing_subject_dir"})
            continue

        p_map: dict[str, Path | None] = {
            "T1": _find_one(sdir, ("*T1_bias.nii*", "*T1.nii*", "*_T1_*.nii*")),
            "T1ce": _find_one(sdir, ("*T1c_bias.nii*", "*T1c.nii*", "*T1GD.nii*", "*T1ce.nii*")),
            "T2": _find_one(sdir, ("*T2_bias.nii*", "*T2.nii*")),
            "FLAIR": _find_one(sdir, ("*FLAIR_bias.nii*", "*FLAIR.nii*")),
            "FA": _find_one(sdir, ("*DTI*FA.nii*", "*_FA.nii*")),
            "MD": _find_one(sdir, ("*DTI*MD.nii*", "*_MD.nii*", "*DTI*TR.nii*")),
        }
        ad_p = _find_one(sdir, ("*DTI*AD.nii*", "*_AD.nii*"))
        rd_p = _find_one(sdir, ("*DTI*RD.nii*", "*_RD.nii*"))
        if ad_p is not None and rd_p is not None:
            p_map["AD"] = ad_p
            p_map["RD"] = rd_p
        else:
            p_map["L1"] = _find_one(sdir, ("*DTI*L1.nii*", "*_L1.nii*"))
            p_map["L2"] = _find_one(sdir, ("*DTI*L2.nii*", "*_L2.nii*"))
            p_map["L3"] = _find_one(sdir, ("*DTI*L3.nii*", "*_L3.nii*"))

        mask_p = _find_one(sdir, ("*tumor_segmentation*.nii*", "*segm*.nii*", "*seg*.nii*"))
        missing = [k for k, v in p_map.items() if v is None]
        if missing or mask_p is None:
            if mask_p is None:
                missing.append("MASK")
            excluded.append({"patient_id": pid, "reason": f"missing_modalities:{','.join(missing)}"})
            continue

        cases.append(
            {
                "patient_id": pid,
                "scan_id": pid,
                "cohort": "UCSF-PDGM",
                "paths": {k: str(v) for k, v in p_map.items() if v is not None},
                "mask_path": str(mask_p),
                "mask_source": "manual",
                "manual_mask_path": str(mask_p),
                "auto_mask_path": None,
            }
        )
    return cases, excluded


def _load_and_harmonize_case(case: dict[str, Any]) -> dict[str, Any]:
    """Load all 8 modalities + mask, harmonize grids, convert TR->MD, scale to 10^-3."""
    p = case["paths"]
    ref_img = sitk.ReadImage(p["T1ce"])
    spacing = tuple(float(x) for x in ref_img.GetSpacing())
    resampled_items: list[str] = []

    imgs: dict[str, sitk.Image] = {"T1ce": ref_img}
    for mname in ("T1", "T2", "FLAIR", "FA"):
        im = sitk.ReadImage(p[mname])
        im_h, was_res = harmonize_grid(im, ref_img, is_mask=False)
        if was_res:
            resampled_items.append(mname)
        imgs[mname] = im_h

    if "AD" in p and "RD" in p:
        for mname in ("AD", "RD"):
            im = sitk.ReadImage(p[mname])
            im_h, was_res = harmonize_grid(im, ref_img, is_mask=False)
            if was_res:
                resampled_items.append(mname)
            imgs[mname] = im_h
        ad_raw = sitk.GetArrayFromImage(imgs["AD"])
        rd_raw = sitk.GetArrayFromImage(imgs["RD"])
    else:
        eig_arrs = {}
        for mname in ("L1", "L2", "L3"):
            im = sitk.ReadImage(p[mname])
            im_h, was_res = harmonize_grid(im, ref_img, is_mask=False)
            if was_res:
                resampled_items.append(mname)
            eig_arrs[mname] = sitk.GetArrayFromImage(im_h).astype(np.float64)
        ad_raw = eig_arrs["L1"]
        rd_raw = 0.5 * (eig_arrs["L2"] + eig_arrs["L3"])

    if "TR" in p:
        tr_im = sitk.ReadImage(p["TR"])
        tr_h, was_res = harmonize_grid(tr_im, ref_img, is_mask=False)
        if was_res:
            resampled_items.append("TR")
        tr_arr = sitk.GetArrayFromImage(tr_h).astype(np.float64)
        md_raw = tr_arr / 3.0
        md_source = "TR/3"
    else:
        md_im = sitk.ReadImage(p["MD"])
        md_h, was_res = harmonize_grid(md_im, ref_img, is_mask=False)
        if was_res:
            resampled_items.append("MD")
        md_raw = sitk.GetArrayFromImage(md_h).astype(np.float64)
        md_source = "MD"

    mask_im = sitk.ReadImage(case["mask_path"])
    mask_h, m_res = harmonize_grid(mask_im, ref_img, is_mask=True)
    if m_res:
        resampled_items.append("MASK")

    # Convert to numpy and standardize diffusivity maps to 10^-3 mm^2/s
    vols = {
        "T1": sitk.GetArrayFromImage(imgs["T1"]).astype(np.float64),
        "T1ce": sitk.GetArrayFromImage(imgs["T1ce"]).astype(np.float64),
        "T2": sitk.GetArrayFromImage(imgs["T2"]).astype(np.float64),
        "FLAIR": sitk.GetArrayFromImage(imgs["FLAIR"]).astype(np.float64),
        "FA": sitk.GetArrayFromImage(imgs["FA"]).astype(np.float64),
    }
    md_scaled, md_scale = scale_diffusivity_to_1e3(md_raw)
    ad_scaled, ad_scale = scale_diffusivity_to_1e3(ad_raw)
    rd_scaled, rd_scale = scale_diffusivity_to_1e3(rd_raw)
    vols["MD"] = md_scaled
    vols["AD"] = ad_scaled
    vols["RD"] = rd_scaled

    # Wrap scaled MD/AD/RD back as SimpleITK images for PyRadiomics
    for dname in ("MD", "AD", "RD"):
        d_im = sitk.GetImageFromArray(vols[dname].astype(np.float32))
        d_im.CopyInformation(ref_img)
        imgs[dname] = d_im

    mask_arr = sitk.GetArrayFromImage(mask_h)
    et_label = detect_et_label(mask_arr)
    ed_mask = mask_arr == 2
    tr_rel_err = verify_tr_consistency(md_scaled, ad_scaled, rd_scaled, ed_mask)

    return {
        "ref_img": ref_img,
        "spacing": spacing,
        "imgs": imgs,
        "vols": vols,
        "mask_img": mask_h,
        "mask_arr": mask_arr,
        "et_label": et_label,
        "resampled": resampled_items,
        "md_source": md_source,
        "scales": {"MD": md_scale, "AD": ad_scale, "RD": rd_scale},
        "tr_vs_eig_rel_err": tr_rel_err,
    }


def _extract_single_patient(case: dict[str, Any]) -> dict[str, Any]:
    """Worker function: extract L1_H1 radial discordance + 16 PyRadiomics blocks."""
    pid = case["patient_id"]
    try:
        loaded = _load_and_harmonize_case(case)
        mask_arr = loaded["mask_arr"]
        et_label = loaded["et_label"]
        uniq = set(np.unique(mask_arr).tolist())
        if not ({1, 2, et_label} <= uniq):
            return {"status": "excluded", "patient_id": pid, "reason": f"missing_required_labels:{sorted(uniq)}"}

        ed_arr = (mask_arr == 2).astype(np.uint8)
        tc_arr = ((mask_arr == 1) | (mask_arr == et_label)).astype(np.uint8)
        if int(ed_arr.sum()) < 50 or int(tc_arr.sum()) < 50:
            return {"status": "excluded", "patient_id": pid, "reason": "roi_under_50_voxels"}

        # 1. Radial discordance
        disc_row = compute_patient_radial_discordance(
            patient_id=pid,
            vols=loaded["vols"],
            mask_img=loaded["mask_img"],
            spacing=loaded["spacing"],
            et_label=et_label,
            include_audit_raw=True,
        )
        disc_row["mask_source"] = case["mask_source"]
        disc_row["cohort"] = case["cohort"]

        # 2. PyRadiomics (2 ROIs x 8 modalities)
        ed_img = sitk.GetImageFromArray(ed_arr)
        ed_img.CopyInformation(loaded["ref_img"])
        tc_img = sitk.GetImageFromArray(tc_arr)
        tc_img.CopyInformation(loaded["ref_img"])
        roi_imgs = {"ED": ed_img, "TC": tc_img}

        rad_row: dict[str, Any] = {"patient_id": pid, "cohort": case["cohort"], "mask_source": case["mask_source"]}
        mod_cfg = {
            "T1": "mri",
            "T1ce": "mri",
            "T2": "mri",
            "FLAIR": "mri",
            "FA": "fa",
            "MD": "diff",
            "AD": "diff",
            "RD": "diff",
        }
        for mod, cfg_key in mod_cfg.items():
            ext = _WORKER_EXTRACTORS[cfg_key]
            im_sitk = loaded["imgs"][mod]
            for roi_name, roi_sitk in roi_imgs.items():
                res = ext.execute(im_sitk, roi_sitk, label=1)
                prefix = f"{mod}_{roi_name}__"
                for k, v in res.items():
                    if k.startswith("diagnostics_"):
                        continue
                    rad_row[prefix + k] = float(v)

        return {
            "status": "ok",
            "patient_id": pid,
            "disc_row": disc_row,
            "rad_row": rad_row,
            "meta": {
                "resampled": loaded["resampled"],
                "scales": loaded["scales"],
                "tr_vs_eig_rel_err": loaded["tr_vs_eig_rel_err"],
            },
        }
    except Exception as exc:
        return {"status": "error", "patient_id": pid, "reason": f"{type(exc).__name__}: {exc}"}


def _extract_icc_perturb_patient(case: dict[str, Any]) -> dict[str, Any]:
    """Worker function: compute original, dilate_+1, erode_-1 radial discordance."""
    loaded = _load_and_harmonize_case(case)
    et_label = loaded["et_label"]
    out: dict[str, dict[str, Any]] = {}
    for mode in ("original", "dilate_+1", "erode_-1"):
        m_pert = perturb_et_mask(loaded["mask_img"], et_label=et_label, mode=mode)
        out[mode] = compute_patient_radial_discordance(
            patient_id=case["patient_id"],
            vols=loaded["vols"],
            mask_img=m_pert,
            spacing=loaded["spacing"],
            et_label=et_label,
            include_audit_raw=False,
        )
    return {"patient_id": case["patient_id"], "modes": out}


def _extract_icc_manual_vs_auto_patient(case: dict[str, Any]) -> dict[str, Any]:
    """Worker function: compute manual vs automated mask radial discordance."""
    loaded = _load_and_harmonize_case(case)
    ref_img = loaded["ref_img"]
    m_man = sitk.ReadImage(case["manual_mask_path"])
    m_man_h, _ = harmonize_grid(m_man, ref_img, is_mask=True)
    m_auto = sitk.ReadImage(case["auto_mask_path"])
    m_auto_h, _ = harmonize_grid(m_auto, ref_img, is_mask=True)

    try:
        et_man = detect_et_label(sitk.GetArrayFromImage(m_man_h))
        et_auto = detect_et_label(sitk.GetArrayFromImage(m_auto_h))
    except ValueError as exc:
        return {"status": "skip", "patient_id": case["patient_id"], "reason": str(exc)}

    return {
        "status": "ok",
        "patient_id": case["patient_id"],
        "manual": compute_patient_radial_discordance(
            case["patient_id"], loaded["vols"], m_man_h, loaded["spacing"], et_man, include_audit_raw=False
        ),
        "automated": compute_patient_radial_discordance(
            case["patient_id"], loaded["vols"], m_auto_h, loaded["spacing"], et_auto, include_audit_raw=False
        ),
    }


def _run_icc_audit(
    ok_cases: list[dict[str, Any]], out_dir: Path, cohort: str, workers: int
) -> dict[str, Any]:
    """Run +-1 vox perturbation ICC (n=50) and real manual-vs-auto ICC."""
    rng = np.random.default_rng(42)
    n_sample = min(50, len(ok_cases))
    idx = np.sort(rng.choice(len(ok_cases), size=n_sample, replace=False))
    sample_cases = [ok_cases[i] for i in idx]

    pert_rows: dict[str, list[dict[str, Any]]] = {"original": [], "dilate_+1": [], "erode_-1": []}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_extract_icc_perturb_patient, sample_cases):
            for m in pert_rows:
                pert_rows[m].append(res["modes"][m])

    df_orig = pd.DataFrame(pert_rows["original"]).set_index("patient_id")
    df_dil = pd.DataFrame(pert_rows["dilate_+1"]).set_index("patient_id")
    df_ero = pd.DataFrame(pert_rows["erode_-1"]).set_index("patient_id")

    # Real manual vs automated mask ICC
    both_cases = [c for c in ok_cases if c["manual_mask_path"] and c["auto_mask_path"]]
    man_rows, auto_rows, skipped_man_auto = [], [], []
    if both_cases:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_extract_icc_manual_vs_auto_patient, both_cases):
                if res["status"] == "ok":
                    man_rows.append(res["manual"])
                    auto_rows.append(res["automated"])
                else:
                    skipped_man_auto.append({"patient_id": res["patient_id"], "reason": res["reason"]})
    df_man = pd.DataFrame(man_rows).set_index("patient_id") if man_rows else pd.DataFrame()
    df_auto = pd.DataFrame(auto_rows).set_index("patient_id") if auto_rows else pd.DataFrame()

    # Evaluate numeric discordance + volume features (skip identifiers, flags, et_label)
    skip_cols = {"cohort", "mask_source", "et_label_used"}
    feat_cols = [
        c
        for c in df_orig.columns
        if c not in skip_cols and not c.endswith("_valid") and pd.api.types.is_numeric_dtype(df_orig[c])
    ]

    icc_records: list[dict[str, Any]] = []
    for col in feat_cols:
        mat_p = np.column_stack([df_orig[col].to_numpy(), df_dil[col].to_numpy(), df_ero[col].to_numpy()])
        n_p = int((~np.isnan(mat_p).any(axis=1)).sum())
        icc_p = compute_icc_3_1_absolute(mat_p)

        if not df_man.empty and col in df_man.columns:
            mat_m = np.column_stack([df_man[col].to_numpy(), df_auto[col].to_numpy()])
            n_m = int((~np.isnan(mat_m).any(axis=1)).sum())
            icc_m = compute_icc_3_1_absolute(mat_m)
        else:
            n_m, icc_m = 0, float("nan")

        family = "m0_volume" if ("_vol" in col or "_voxels" in col or "ratio" in col or "pct" in col or "dist" in col) else "discordance"
        icc_records.append(
            {
                "feature": col,
                "family": family,
                "icc_perturb_50": icc_p,
                "n_perturb": n_p,
                "icc_manual_vs_auto": icc_m,
                "n_manual_auto": n_m,
            }
        )

    icc_df = pd.DataFrame(icc_records)
    icc_path = out_dir / f"{cohort}_icc_stability.parquet"
    icc_df.to_parquet(icc_path, index=False)

    def _summarize_icc(series: pd.Series) -> dict[str, Any]:
        s = series.dropna()
        if s.empty:
            return {"n_features": 0}
        q25, med, q75 = np.percentile(s, [25, 50, 75])
        return {
            "n_features": int(len(s)),
            "median": round(float(med), 4),
            "q25": round(float(q25), 4),
            "q75": round(float(q75), 4),
            "pct_ge_0_75": round(100.0 * float((s >= 0.75).mean()), 2),
            "pct_ge_0_90": round(100.0 * float((s >= 0.90).mean()), 2),
        }

    disc_only = icc_df[icc_df["family"] == "discordance"]
    return {
        "icc_parquet": str(icc_path),
        "n_perturb_subjects": n_sample,
        "n_manual_vs_auto_subjects": len(man_rows),
        "n_manual_vs_auto_skipped": len(skipped_man_auto),
        "manual_vs_auto_skipped": skipped_man_auto,
        "perturb_all_features": _summarize_icc(icc_df["icc_perturb_50"]),
        "perturb_discordance_only": _summarize_icc(disc_only["icc_perturb_50"]),
        "manual_vs_auto_all_features": _summarize_icc(icc_df["icc_manual_vs_auto"]),
        "manual_vs_auto_discordance_only": _summarize_icc(disc_only["icc_manual_vs_auto"]),
    }


def _save_checkpoints(
    disc_rows: list[dict[str, Any]],
    rad_rows: list[dict[str, Any]],
    disc_ckpt: Path,
    rad_ckpt: Path,
) -> None:
    if disc_rows:
        pd.DataFrame(disc_rows).to_parquet(disc_ckpt, index=False)
    if rad_rows:
        pd.DataFrame(rad_rows).to_parquet(rad_ckpt, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cohort-agnostic L1_H1 + M1/M2 IBSI extractor")
    ap.add_argument("--cohort", required=True, choices=["upenn", "ucsf"])
    ap.add_argument("--nifti-dir", required=True, type=Path)
    ap.add_argument("--clinical-parquet", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--checkpoint-every", type=int, default=15)
    ap.add_argument("--run-icc-audit", action="store_true")
    ap.add_argument("--icc-only", action="store_true", help="Run ICC audit & report on existing parquets")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clin_df = pd.read_parquet(args.clinical_parquet)

    if args.cohort == "upenn":
        cases, excluded = _discover_upenn_cases(args.nifti_dir, clin_df)
    else:
        cases, excluded = _discover_ucsf_cases(args.nifti_dir, clin_df)

    disc_out = args.output_dir / f"{args.cohort}_l1h1_discordance.parquet"
    rad_out = args.output_dir / f"{args.cohort}_m1_m2_ibsi_radiomics.parquet"
    disc_ckpt = args.output_dir / f"{args.cohort}_l1h1_discordance.checkpoint.parquet"
    rad_ckpt = args.output_dir / f"{args.cohort}_m1_m2_ibsi_radiomics.checkpoint.parquet"

    resampled_log: list[dict[str, Any]] = []
    tr_rel_errs: list[float] = []
    scale_factors: list[dict[str, float]] = []

    if args.icc_only:
        disc_df = pd.read_parquet(disc_out)
        rad_df = pd.read_parquet(rad_out)
        ok_ids = set(disc_df["patient_id"])
        for c in cases:
            if c["patient_id"] not in ok_ids:
                excluded.append({"patient_id": c["patient_id"], "reason": "excluded_during_extraction_missing_labels_or_roi"})
    else:
        disc_rows: list[dict[str, Any]] = []
        rad_rows: list[dict[str, Any]] = []
        done_ids: set[str] = set()
        if disc_ckpt.is_file() and rad_ckpt.is_file():
            d_prev = pd.read_parquet(disc_ckpt)
            r_prev = pd.read_parquet(rad_ckpt)
            common = set(d_prev["patient_id"]).intersection(set(r_prev["patient_id"]))
            if common:
                disc_rows = d_prev[d_prev["patient_id"].isin(common)].to_dict(orient="records")
                rad_rows = r_prev[r_prev["patient_id"].isin(common)].to_dict(orient="records")
                done_ids = common
        elif disc_out.is_file() and rad_out.is_file():
            d_prev = pd.read_parquet(disc_out)
            r_prev = pd.read_parquet(rad_out)
            common = set(d_prev["patient_id"]).intersection(set(r_prev["patient_id"]))
            if common:
                disc_rows = d_prev[d_prev["patient_id"].isin(common)].to_dict(orient="records")
                rad_rows = r_prev[r_prev["patient_id"].isin(common)].to_dict(orient="records")
                done_ids = common

        pending = [c for c in cases if c["patient_id"] not in done_ids]
        print(f"[{args.cohort}] Eligible={len(clin_df)} | Discovered={len(cases)} | Resumed={len(done_ids)} | Pending={len(pending)}")

        ok_ids = set(done_ids)

        if pending:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
                futures = {ex.submit(_extract_single_patient, c): c["patient_id"] for c in pending}
                for i, fut in enumerate(as_completed(futures), 1):
                    res = fut.result()
                    if res["status"] == "ok":
                        disc_rows.append(res["disc_row"])
                        rad_rows.append(res["rad_row"])
                        ok_ids.add(res["patient_id"])
                        meta = res["meta"]
                        if meta["resampled"]:
                            resampled_log.append({"patient_id": res["patient_id"], "resampled": meta["resampled"]})
                        if np.isfinite(meta["tr_vs_eig_rel_err"]):
                            tr_rel_errs.append(meta["tr_vs_eig_rel_err"])
                        scale_factors.append(meta["scales"])
                    else:
                        excluded.append({"patient_id": res["patient_id"], "reason": res["reason"]})

                    if i % args.checkpoint_every == 0:
                        _save_checkpoints(disc_rows, rad_rows, disc_ckpt, rad_ckpt)
                        print(f"  Progress: {len(done_ids) + i}/{len(cases)} processed (ok={len(disc_rows)}, excl={len(excluded)})", flush=True)

        disc_df = pd.DataFrame(disc_rows).sort_values("patient_id").reset_index(drop=True)
        rad_df = pd.DataFrame(rad_rows).sort_values("patient_id").reset_index(drop=True)
        disc_df.to_parquet(disc_out, index=False)
        rad_df.to_parquet(rad_out, index=False)

        # Clean up checkpoints after successful final write
        for ck in (disc_ckpt, rad_ckpt):
            if ck.is_file():
                ck.unlink()

    # Shell occupancy + NaN/Inf audit
    shell_occ = {}
    for s in ("S1", "S2", "S3", "S4"):
        shell_occ[s] = {
            "pct_ge_50_voxels": round(100.0 * float(disc_df[f"{s}_valid"].mean()), 2),
            "median_valid_voxels": float(disc_df[f"{s}_voxels"].median()),
        }

    rad_num = rad_df.select_dtypes(include=[np.number])
    disc_num = disc_df.select_dtypes(include=[np.number])

    icc_summary: dict[str, Any] = {}
    if args.run_icc_audit:
        ok_cases = [c for c in cases if c["patient_id"] in ok_ids]
        icc_summary = _run_icc_audit(ok_cases, args.output_dir, args.cohort, args.workers)

    elapsed = round(time.perf_counter() - t0, 2)
    audit = {
        "cohort": args.cohort,
        "n_clinical_input": int(len(clin_df)),
        "n_extracted": int(len(disc_df)),
        "n_excluded": int(len(excluded)),
        "excluded": excluded,
        "resampled_cases_count": len(resampled_log),
        "resampled_cases": resampled_log[:20],
        "tr_vs_eig_median_rel_error": round(float(np.median(tr_rel_errs)), 6) if tr_rel_errs else None,
        "dti_scale_factors_unique": {
            k: sorted({sf[k] for sf in scale_factors}) for k in ("MD", "AD", "RD")
        } if scale_factors else {},
        "shell_occupancy": shell_occ,
        "outputs": {
            "discordance_parquet": str(disc_out),
            "discordance_shape": list(disc_df.shape),
            "discordance_nan_cells": int(disc_num.isna().sum().sum()),
            "discordance_inf_cells": int(np.isinf(disc_num.to_numpy()).sum()),
            "radiomics_parquet": str(rad_out),
            "radiomics_shape": list(rad_df.shape),
            "radiomics_nan_cells": int(rad_num.isna().sum().sum()),
            "radiomics_inf_cells": int(np.isinf(rad_num.to_numpy()).sum()),
        },
        "icc_audit": icc_summary,
        "wall_clock_sec": elapsed,
        "wall_clock_min": round(elapsed / 60.0, 2),
    }

    phase = "phase2b" if args.cohort == "ucsf" else "phase2a"
    report_path = REPO / f"projects/p01_gbm_peritumoral/reports/{phase}_{args.cohort}_extraction_audit.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
