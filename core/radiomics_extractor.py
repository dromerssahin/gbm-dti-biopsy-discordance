"""Reusable IBSI-compliant multi-compartment radiomics extractor (BraTS-style GBM masks).

A *case* is a dict: {"patient_id", "t1ce", "flair", "seg"} (file paths).
Public entry point: ``run_extraction``.
"""
from __future__ import annotations

import json
import logging
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

log = logging.getLogger("radiomics_extractor")

MIN_ROI_VOXELS = 50
STRICT_TOL = 1e-6      # below: geometry considered identical
MINOR_TOL = 1e-3       # between STRICT and MINOR: float noise -> resample mask (NN)
MODALITIES = ("T1ce", "FLAIR")
ROIS = ("TC", "ED")
REQUIRED_SETTINGS = {
    "resampledPixelSpacing": [1, 1, 1], "interpolator": "sitkBSpline", "normalize": True,
    "normalizeScale": 100, "removeOutliers": 3, "binWidth": 5,
}
REQUIRED_CLASSES = {"shape", "firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"}


# ----------------------------------------------------------------------------- config
def load_ibsi_config(path: str | Path) -> dict:
    """Load and strictly validate the IBSI PyRadiomics YAML (no hardcoded params)."""
    cfg = yaml.safe_load(Path(path).read_text())
    setting = cfg.get("setting", {})
    for k, v in REQUIRED_SETTINGS.items():
        if setting.get(k) != v:
            raise ValueError(f"IBSI config violation: setting.{k}={setting.get(k)!r}, expected {v!r}")
    missing = REQUIRED_CLASSES - set(cfg.get("featureClass", {}))
    if missing:
        raise ValueError(f"IBSI config missing feature classes: {sorted(missing)}")
    it = cfg.get("imageType", {})
    if not {"Original", "LoG", "Wavelet"} <= set(it) or list(it["LoG"].get("sigma", [])) != [1.0, 2.0, 3.0]:
        raise ValueError("IBSI config must define Original + LoG(sigma=[1,2,3]) + Wavelet")
    return cfg


# ------------------------------------------------------------------- label harmonization
def label_inventory(seg_paths: Iterable[str | Path]) -> Counter:
    """Count in how many cases each label value occurs."""
    inv: Counter = Counter()
    for p in seg_paths:
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
        for v in np.unique(arr):
            inv[int(v)] += 1
    return inv


def detect_et_label(inventory: Counter) -> int:
    """ET=4 (classic BraTS/UPenn/UCSF) or ET=3 (BraTS 2023+)."""
    if inventory.get(4):
        if inventory.get(3):
            log.warning("Both labels 3 and 4 present %s; using 4 as ET.", dict(inventory))
        return 4
    if inventory.get(3):
        return 3
    raise ValueError(f"No enhancing-tumor label (3 or 4) found in inventory {dict(inventory)}")


def build_masks(seg_arr: np.ndarray, et_label: int) -> dict[str, np.ndarray]:
    return {"TC": np.isin(seg_arr, (1, et_label)), "ED": seg_arr == 2}


# ------------------------------------------------------------------------------ QC
def _geometry_delta(a: sitk.Image, b: sitk.Image) -> tuple[bool, float]:
    """Return (size_and_spacing_ok, max abs delta of origin/direction/spacing)."""
    if a.GetSize() != b.GetSize():
        return False, float("inf")
    d = max(
        max(abs(x - y) for x, y in zip(a.GetSpacing(), b.GetSpacing())),
        max(abs(x - y) for x, y in zip(a.GetOrigin(), b.GetOrigin())),
        max(abs(x - y) for x, y in zip(a.GetDirection(), b.GetDirection())),
    )
    return True, d


def _align_mask(img: sitk.Image, mask: sitk.Image) -> tuple[sitk.Image | None, str]:
    """Return (mask aligned to img or None, status in {'ok','resampled','geometry_mismatch'})."""
    ok, d = _geometry_delta(img, mask)
    if ok and d <= STRICT_TOL:
        return mask, "ok"
    if ok and d <= MINOR_TOL:
        return sitk.Resample(mask, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, mask.GetPixelID()), "resampled"
    return None, f"geometry_mismatch(size={img.GetSize()} vs {mask.GetSize()}, max_delta={d:.4g})"


def qc_case(case: dict, et_label: int) -> dict:
    """Pre-extraction QC. Returns dict with ok, reason, resampled[modality], volumes."""
    out = {"patient_id": case["patient_id"], "ok": False, "reason": None, "resampled": [], "labels": {}}
    try:
        seg = sitk.ReadImage(str(case["seg"]))
        imgs = {"T1ce": sitk.ReadImage(str(case["t1ce"])), "FLAIR": sitk.ReadImage(str(case["flair"]))}
    except Exception as e:  # unreadable NIfTI
        out["reason"] = f"unreadable_nifti: {type(e).__name__}: {e}"
        return out
    seg_arr = sitk.GetArrayFromImage(seg)
    out["labels"] = {int(k): int(v) for k, v in zip(*np.unique(seg_arr, return_counts=True))}
    for mod, img in imgs.items():
        m, status = _align_mask(img, seg)
        if m is None:
            out["reason"] = f"{mod}: {status}"
            return out
        if status == "resampled":
            out["resampled"].append(mod)
    masks = build_masks(seg_arr, et_label)
    for roi, m in masks.items():
        if int(m.sum()) < MIN_ROI_VOXELS:
            out["reason"] = f"empty_roi: {roi} has {int(m.sum())} voxels (<{MIN_ROI_VOXELS})"
            return out
    vox = float(np.prod(seg.GetSpacing()))
    tc, ed = masks["TC"].sum() * vox, masks["ED"].sum() * vox
    out["volumes"] = {"TC_vol_mm3": float(tc), "ED_vol_mm3": float(ed),
                      "ED_to_TC_ratio": float(ed / tc) if tc > 0 else float("nan")}
    out["ok"] = True
    return out


# ------------------------------------------------------------------------ extraction
def _extract_pair(args) -> tuple[str, str, dict, str | None]:
    """Worker: one modality-ROI pair. Returns (patient_id, prefix, features, error)."""
    pid, mod, roi, img_path, seg_path, et_label, params_path = args
    prefix = f"{mod}_{roi}"
    try:
        from radiomics import featureextractor  # imported in worker (process-safe)
        logging.getLogger("radiomics").setLevel(logging.ERROR)
        img = sitk.ReadImage(str(img_path))
        seg = sitk.ReadImage(str(seg_path))
        aligned, status = _align_mask(img, seg)
        if aligned is None:
            return pid, prefix, {}, status
        arr = sitk.GetArrayFromImage(aligned)
        bin_mask = sitk.GetImageFromArray(build_masks(arr, et_label)[roi].astype(np.uint8))
        bin_mask.CopyInformation(img)
        ext = featureextractor.RadiomicsFeatureExtractor(str(params_path))
        res = ext.execute(img, bin_mask, label=1)
        feats = {f"{prefix}__{k}": float(np.asarray(v)) for k, v in res.items()
                 if not k.startswith("diagnostics_")}
        return pid, prefix, feats, None
    except Exception as e:
        return pid, prefix, {}, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------- checkpointing
def _ckpt_paths(out_parquet: Path) -> tuple[Path, Path]:
    return out_parquet.with_suffix(".checkpoint.parquet"), out_parquet.with_suffix(".checkpoint_state.json")


def _load_state(out_parquet: Path):
    ck, st = _ckpt_paths(out_parquet)
    df = pd.read_parquet(ck) if ck.exists() else pd.DataFrame()
    state = json.loads(st.read_text()) if st.exists() else {"excluded": {}, "resampled": {}, "labels": {}}
    return df, state


def _save_state(out_parquet: Path, df: pd.DataFrame, state: dict) -> None:
    ck, st = _ckpt_paths(out_parquet)
    df.to_parquet(ck, index=False)
    st.write_text(json.dumps(state, indent=2))


# -------------------------------------------------------------------------- main API
def run_extraction(cases: list[dict], cohort: str, out_parquet: str | Path, audit_json: str | Path,
                   params_yaml: str | Path = "configs/ibsi_mri_params.yaml",
                   checkpoint_every: int = 10, max_workers: int | None = None,
                   et_label: int | None = None) -> pd.DataFrame:
    out_parquet, audit_json = Path(out_parquet), Path(audit_json)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    load_ibsi_config(params_yaml)  # strict validation (raises)

    inventory = label_inventory(c["seg"] for c in cases)
    if et_label is None:
        et_label = detect_et_label(inventory)
    log.info("[%s] label inventory (cases containing label): %s -> ET label=%d",
             cohort, dict(sorted(inventory.items())), et_label)

    done_df, state = _load_state(out_parquet)
    done_ids = set(done_df["patient_id"]) if len(done_df) else set()
    skip = done_ids | set(state["excluded"])
    todo = [c for c in cases if c["patient_id"] not in skip]
    log.info("[%s] %d discovered, %d already processed (resume), %d to do",
             cohort, len(cases), len(skip & {c['patient_id'] for c in cases}), len(todo))

    rows, since_ckpt = [], 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for case in todo:
            pid = case["patient_id"]
            qc = qc_case(case, et_label)
            if not qc["ok"]:
                state["excluded"][pid] = qc["reason"]
                log.warning("[%s] EXCLUDED %s: %s", cohort, pid, qc["reason"])
                continue
            if qc["resampled"]:
                state["resampled"][pid] = qc["resampled"]
                log.info("[%s] mask resampled (NN) for %s: %s", cohort, pid, qc["resampled"])
            state["labels"][pid] = qc["labels"]
            jobs = [(pid, mod, roi, case["t1ce" if mod == "T1ce" else "flair"], case["seg"],
                     et_label, str(params_yaml)) for mod in MODALITIES for roi in ROIS]
            results = list(pool.map(_extract_pair, jobs))
            errs = [f"{p}: {e}" for _, p, _, e in results if e]
            if errs:
                state["excluded"][pid] = "extraction_failed: " + "; ".join(errs)
                log.warning("[%s] EXCLUDED %s: %s", cohort, pid, state["excluded"][pid])
                continue
            row = {"patient_id": pid, "cohort": cohort, **qc["volumes"]}
            for _, _, f, _ in results:
                row.update(f)
            rows.append(row)
            since_ckpt += 1
            if since_ckpt >= checkpoint_every:
                done_df = pd.concat([done_df, pd.DataFrame(rows)], ignore_index=True)
                _save_state(out_parquet, done_df, state)
                rows, since_ckpt = [], 0
                log.info("[%s] checkpoint saved: %d patients", cohort, len(done_df))
    if rows:
        done_df = pd.concat([done_df, pd.DataFrame(rows)], ignore_index=True)
    _save_state(out_parquet, done_df, state)

    final = done_df[done_df["patient_id"].isin({c["patient_id"] for c in cases})].reset_index(drop=True)
    final.to_parquet(out_parquet, index=False)

    feat_cols = [c for c in final.columns if "__" in c]
    vals = final[feat_cols].to_numpy(dtype=float) if len(final) else np.empty((0, 0))
    lab_dist: Counter = Counter()
    for labs in state["labels"].values():
        for k, v in labs.items():
            lab_dist[str(k)] += v
    audit = {
        "cohort": cohort,
        "total_discovered": len(cases),
        "extracted_count": int(len(final)),
        "excluded": {k: v for k, v in state["excluded"].items() if k in {c["patient_id"] for c in cases}},
        "resampled_masks": state["resampled"],
        "feature_count": len(feat_cols),
        "nan_inf_count": int((~np.isfinite(vals)).sum()),
        "et_label_used": et_label,
        "label_inventory_cases": {str(k): v for k, v in sorted(inventory.items())},
        "label_voxel_distribution": dict(lab_dist),
        "params_yaml": str(params_yaml),
    }
    audit_json.write_text(json.dumps(audit, indent=2))
    return final
