"""Local dry-run: synthetic NIfTI patients -> extractor -> checks. Run: uv run python scripts/test_p01_extractor_dryrun.py"""
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import radiomics_extractor as rx  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def make_patient(d: Path, pid: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[:64, :64, :64]
    seg = np.zeros((64, 64, 64), np.uint8)
    r2 = (z - 32) ** 2 + (y - 32) ** 2 + (x - 32) ** 2
    seg[r2 < 18 ** 2] = 2
    seg[r2 < 11 ** 2] = 1
    seg[r2 < 6 ** 2] = 4
    case = {"patient_id": pid}
    for name, base in (("t1ce", 100), ("flair", 150)):
        arr = rng.normal(base, 15, seg.shape) + 60 * (seg == 4) + 30 * (seg == 2) - 20 * (seg == 1)
        img = sitk.GetImageFromArray(arr.astype(np.float32))
        sitk.WriteImage(img, str(d / f"{pid}_{name}.nii.gz"))
        case[name] = d / f"{pid}_{name}.nii.gz"
    s = sitk.GetImageFromArray(seg)
    sitk.WriteImage(s, str(d / f"{pid}_seg.nii.gz"))
    case["seg"] = d / f"{pid}_seg.nii.gz"
    return case


def main():
    tmp = Path(tempfile.mkdtemp(prefix="p01_dryrun_", dir=ROOT))
    checks = {}
    try:
        cases = [make_patient(tmp, f"SYN_{i:03d}", i) for i in (1, 2, 3)]
        out, audit_p = tmp / "feat.parquet", tmp / "qc_extraction_audit.json"
        cfg = ROOT / "configs/ibsi_mri_params.yaml"
        # first pass: patients 1-2 only, then resume with all 3
        rx.run_extraction(cases[:2], "SYN", out, audit_p, cfg, checkpoint_every=10)
        n_before = len(pd.read_parquet(rx._ckpt_paths(out)[0]))
        df = rx.run_extraction(cases, "SYN", out, audit_p, cfg, checkpoint_every=10)
        audit = json.loads(audit_p.read_text())
        feats = [c for c in df.columns if "__" in c]
        vals = df[feats].to_numpy(float)
        checks["resume (2 -> 3 patients)"] = n_before == 2 and len(df) == 3
        checks["parquet rows == 3"] = df.shape[0] == 3
        checks["no NaN/Inf"] = bool(np.isfinite(vals).all())
        checks["prefixes present"] = all(any(c.startswith(p + "__") for c in feats)
                                         for p in ("T1ce_TC", "T1ce_ED", "FLAIR_TC", "FLAIR_ED"))
        checks["volume cols"] = {"TC_vol_mm3", "ED_vol_mm3", "ED_to_TC_ratio"} <= set(df.columns)
        checks["audit valid"] = (audit["extracted_count"] == 3 and audit["total_discovered"] == 3
                                 and audit["nan_inf_count"] == 0 and audit["feature_count"] == len(feats)
                                 and audit["et_label_used"] == 4 and not audit["excluded"])
        print(f"\nParquet shape: {df.shape}; features: {len(feats)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    checks["temp files cleaned"] = not tmp.exists()
    print("\n" + f"{'CHECK':<32}STATUS\n" + "-" * 42)
    for k, v in checks.items():
        print(f"{k:<32}{'PASS' if v else 'FAIL'}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
