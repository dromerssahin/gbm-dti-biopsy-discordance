"""CLI: radiomics extraction restricted to eligible patient_ids in a harmonized clinical parquet.

uv run python projects/p01_gbm_peritumoral/src/run_extraction.py --cohort upenn --data-dir DIR \
    --clinical-parquet X.parquet --params-yaml configs/ibsi_mri_params.yaml \
    --output-parquet out.parquet --audit-json audit.json --workers 4
"""
import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from core.radiomics_extractor import run_extraction  # noqa: E402

COHORTS = {
    "upenn": {"name": "UPenn-GBM", "id": re.compile(r"(UPENN-GBM-\d{5})_(\d+)", re.I), "baseline": "11"},
    "ucsf": {"name": "UCSF-PDGM", "id": re.compile(r"(UCSF-PDGM-)(\d+)", re.I), "baseline": None},
}
T1 = re.compile(r"_(T1GD|T1c)\.nii(\.gz)?$", re.I)
FL = re.compile(r"_FLAIR\.nii(\.gz)?$", re.I)
# preference order: manual/final segmentation before automated
SEG = [re.compile(p, re.I) for p in (r"(?<!approx)_segm\.nii", r"_tumor_segmentation\.nii", r"_automated_approx_segm\.nii")]


def canon(cohort: str, name: str):
    m = COHORTS[cohort]["id"].search(name)
    if not m:
        return None
    if cohort == "upenn":
        return m.group(1).upper() if m.group(2) == COHORTS[cohort]["baseline"] else None
    if "_FU" in name.upper():  # follow-up scan
        return None
    return f"UCSF-PDGM-{int(m.group(2)):04d}"


def discover(cohort: str, data_dir: Path, eligible: set[str]) -> tuple[list[dict], list[str]]:
    found: dict[str, dict] = {}
    for f in sorted(data_dir.rglob("*.nii*")):
        pid = canon(cohort, f.name)
        if pid is None or pid not in eligible:
            continue
        d = found.setdefault(pid, {"patient_id": pid, "_segs": []})
        if T1.search(f.name):
            d["t1ce"] = f
        elif FL.search(f.name):
            d["flair"] = f
        else:
            for rank, p in enumerate(SEG):
                if p.search(f.name):
                    d["_segs"].append((rank, f))
                    break
    cases = []
    for pid, d in found.items():
        segs = d.pop("_segs")
        if segs:
            d["seg"] = min(segs, key=lambda t: t[0])[1]
        if all(k in d for k in ("t1ce", "flair", "seg")):
            cases.append(d)
    missing = sorted(eligible - {c["patient_id"] for c in cases})
    return cases, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=list(COHORTS))
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--clinical-parquet", required=True, type=Path)
    ap.add_argument("--params-yaml", required=True, type=Path)
    ap.add_argument("--output-parquet", required=True, type=Path)
    ap.add_argument("--audit-json", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    eligible = set(pd.read_parquet(a.clinical_parquet)["patient_id"])
    cases, missing = discover(a.cohort, a.data_dir, eligible)
    logging.info("%d eligible, %d with complete T1ce+FLAIR+seg, %d missing imaging",
                 len(eligible), len(cases), len(missing))
    if missing:
        logging.warning("Eligible but no complete imaging (first 10): %s", missing[:10])
    df = run_extraction(cases, COHORTS[a.cohort]["name"], a.output_parquet, a.audit_json,
                        a.params_yaml, checkpoint_every=10, max_workers=a.workers)
    import json
    audit = json.loads(a.audit_json.read_text())
    audit["eligible_clinical"] = len(eligible)
    audit["eligible_missing_imaging"] = missing
    a.audit_json.write_text(json.dumps(audit, indent=2))
    print(f"Done: {df.shape} -> {a.output_parquet}")


if __name__ == "__main__":
    main()
