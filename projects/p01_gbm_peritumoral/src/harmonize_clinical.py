"""Zero-assumption clinical harmonizer for UPenn-GBM + UCSF-PDGM with CONSORT tracking.

Column mappings are taken from the inspected raw CSVs (see print_raw_inspection output):
UPenn  : ID (UPENN-GBM-#####_11|_21), Gender, Age_at_scan_years, Survival_from_surgery_days_UPDATED,
         Survival_Status {Deceased, Alive, Lost to Follow-up, Deceased - uncertain date of death},
         Survival_Censor (follow-up time for non-deceased), IDH1 {Wildtype, NOS/NEC, Mutated},
         MGMT {Methylated, Unmethylated, Indeterminate, Not Available}, GTR_over90percent {Y,N,Not Applicable,Not Available}
UCSF   : ID (UCSF-PDGM-###), Sex, Age at MRI, WHO CNS Grade, Final pathologic diagnosis (WHO 2021), IDH,
         MGMT status {positive, negative, indeterminate, unknown}, 1-dead 0-alive, OS, EOR {GTR, STR, biopsy}

Run: uv run python projects/p01_gbm_peritumoral/src/harmonize_clinical.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from core.leakage_guard import assert_patient_disjoint  # noqa: E402

P01 = REPO / "projects/p01_gbm_peritumoral"
RAW = P01 / "data/raw"
PROC = P01 / "data/processed"
UPENN_CSV = RAW / "UPENN-GBM_clinical_info_v2.1.csv"
UCSF_CSV = RAW / "UCSF-PDGM-metadata_v5.csv"
HORIZON = 365


def print_raw_inspection(df: pd.DataFrame, name: str, cols: list[str]) -> dict:
    print(f"\n=== RAW {name}: {df.shape[0]} rows x {df.shape[1]} cols ===\n{list(df.columns)}")
    out = {"rows": len(df), "columns": list(df.columns), "value_counts": {}}
    for c in cols:
        vc = df[c].value_counts(dropna=False)
        print(f"-- {c}\n{vc.to_string()}")
        out["value_counts"][c] = {str(k): int(v) for k, v in vc.items()}
    return out


def _finish(df: pd.DataFrame, cohort: str, log: dict) -> pd.DataFrame:
    """Shared stages 3-5: valid OS/event, retain all valid OS with nullable 12m endpoint."""
    bad = df["os_days"].isna() | df["event"].isna()
    log["excluded_missing_or_ambiguous_os_or_vital"] = int(bad.sum())
    log["excluded_missing_or_ambiguous_ids"] = df.loc[bad, "patient_id"].tolist()
    df = df[~bad].copy()
    log["n_valid_os_vital"] = len(df)
    cens = (df["event"] == 0) & (df["os_days"] <= HORIZON)
    log["censored_before_365d"] = int(cens.sum())
    df["mortality_12m"] = np.where(
        cens,
        np.nan,
        np.where((df["event"] == 1) & (df["os_days"] <= HORIZON), 1.0, 0.0),
    ).astype(float)
    m12 = df["mortality_12m"].dropna()
    log["n_eligible_12m"] = int(len(m12))
    log["mortality_12m_events"] = int((m12 == 1.0).sum())
    log["mortality_12m_rate_pct"] = round(100 * m12.mean(), 2) if len(m12) else None
    log["median_os_days"] = float(df["os_days"].median()) if len(df) else None
    log["missingness_pct"] = {c: round(100 * df[c].isna().mean(), 2)
                              for c in ("age", "sex", "mgmt_status", "eor_gtr")}
    assert df["patient_id"].is_unique
    df["cohort"] = cohort
    return df.reset_index(drop=True)


def harmonize_upenn(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"initial_rows": len(raw)}
    df = raw.copy()
    m = df["ID"].str.extract(r"^(UPENN-GBM-\d{5})_(\d+)$")
    assert m.notna().all().all(), "Unexpected UPenn ID format"
    df["patient_id"], df["scan_suffix"] = m[0], m[1]
    df["scan_id"] = df["ID"]
    log["scan_suffix_counts"] = df["scan_suffix"].value_counts().to_dict()
    df = df[df["scan_suffix"] == "11"].copy()  # pre-operative baseline only
    assert df["patient_id"].is_unique
    log["n_baseline_only"] = len(df)

    # IDH stage. NOTE: the UPenn file has no grade/diagnosis column; cohort is GBM by dataset design.
    log["idh_counts_at_baseline"] = df["IDH1"].value_counts(dropna=False).astype(int).to_dict()
    log["excluded_idh_nos_nec_or_na"] = int((~df["IDH1"].isin(["Wildtype", "Mutated"])).sum())
    log["excluded_idh_mutated"] = int((df["IDH1"] == "Mutated").sum())
    df = df[df["IDH1"] == "Wildtype"].copy()
    log["n_idh_wildtype_gbm"] = len(df)

    # survival: Deceased -> UPDATED days, event 1; Alive / Lost to follow-up -> Survival_Censor days, event 0;
    # anything else (e.g. 'uncertain date of death') is ambiguous -> NaN -> excluded.
    upd = pd.to_numeric(df["Survival_from_surgery_days_UPDATED"], errors="coerce")
    cen = pd.to_numeric(df["Survival_Censor"], errors="coerce")
    st = df["Survival_Status"]
    df["event"] = np.select([st == "Deceased", st.isin(["Alive", "Lost to Follow-up"])], [1.0, 0.0], np.nan)
    df["os_days"] = np.select([st == "Deceased", st.isin(["Alive", "Lost to Follow-up"])], [upd, cen], np.nan)
    log["survival_status_counts_in_idh_wt"] = st.value_counts(dropna=False).astype(int).to_dict()

    df["age"] = pd.to_numeric(df["Age_at_scan_years"], errors="coerce")
    df["sex"] = df["Gender"].map({"M": "M", "F": "F"})
    df["mgmt_status"] = df["MGMT"].map({"Methylated": "methylated", "Unmethylated": "unmethylated"})
    df["eor_gtr"] = df["GTR_over90percent"].map({"Y": 1.0, "N": 0.0})
    df = _finish(df, "UPenn-GBM", log)
    cols = ["patient_id", "scan_id", "cohort", "age", "sex", "mgmt_status", "eor_gtr", "os_days", "event",
            "mortality_12m"]
    return df[cols], log


def harmonize_ucsf(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log = {"initial_rows": len(raw)}
    df = raw.copy()
    is_base = df["ID"].str.match(r"^UCSF-PDGM-\d+$")
    assert df.loc[~is_base, "ID"].str.match(r"^UCSF-PDGM-\d+_FU\d+d$").all(), "Unexpected UCSF ID format"
    log["followup_scan_rows_excluded"] = int((~is_base).sum())
    df = df[is_base].copy()  # '_FU###d' rows are follow-up scans
    df["patient_id"] = df["ID"].str.extract(r"^UCSF-PDGM-(\d+)$")[0].astype(int).map(lambda n: f"UCSF-PDGM-{n:04d}")
    df["scan_id"] = df["ID"]
    assert df["patient_id"].is_unique
    log["n_baseline_only"] = len(df)

    log["grade_counts"] = df["WHO CNS Grade"].value_counts(dropna=False).astype(int).to_dict()
    log["diagnosis_counts"] = df["Final pathologic diagnosis (WHO 2021)"].value_counts(dropna=False).to_dict()
    gbm = (df["WHO CNS Grade"] == 4) & (df["Final pathologic diagnosis (WHO 2021)"] == "Glioblastoma, IDH-wildtype")
    wt = df["IDH"] == "wildtype"
    log["excluded_grade_2_3"] = int(df["WHO CNS Grade"].isin([2, 3]).sum())
    log["excluded_idh_mutated"] = int((~wt & df["IDH"].notna() & (df["IDH"] != "unknown")).sum())
    log["excluded_idh_nos_nec_or_na"] = int((df["IDH"].isna() | (df["IDH"] == "unknown")).sum())
    log["excluded_not_gbm_or_idh_discordant"] = int((~(gbm & wt)).sum())
    df = df[gbm & wt].copy()
    log["n_idh_wildtype_gbm"] = len(df)

    df["event"] = pd.to_numeric(df["1-dead 0-alive"], errors="coerce").where(lambda s: s.isin([0, 1]))
    df["os_days"] = pd.to_numeric(df["OS"], errors="coerce")
    log["vital_counts_in_idh_wt"] = df["1-dead 0-alive"].value_counts(dropna=False).astype(int).to_dict()

    df["age"] = pd.to_numeric(df["Age at MRI"], errors="coerce")
    df["sex"] = df["Sex"].map({"M": "M", "F": "F"})
    df["mgmt_status"] = df["MGMT status"].map({"positive": "methylated", "negative": "unmethylated"})
    df["eor_gtr"] = df["EOR"].map({"GTR": 1.0, "STR": 0.0, "biopsy": 0.0})
    df["biopsy_prior_to_imaging"] = df["Biopsy prior to imaging"].astype(str)
    df = _finish(df, "UCSF-PDGM", log)
    log["biopsy_prior_os_valid"] = df["biopsy_prior_to_imaging"].value_counts(dropna=False).to_dict()
    log["biopsy_prior_12m_valid"] = df.loc[df["mortality_12m"].notna(), "biopsy_prior_to_imaging"].value_counts(dropna=False).to_dict()
    cols = ["patient_id", "scan_id", "cohort", "age", "sex", "mgmt_status", "eor_gtr",
            "biopsy_prior_to_imaging", "os_days", "event", "mortality_12m"]
    return df[cols], log


def main() -> None:
    up_raw, uc_raw = pd.read_csv(UPENN_CSV), pd.read_csv(UCSF_CSV)
    audit = {"raw": {
        "UPenn-GBM": print_raw_inspection(up_raw, "UPenn-GBM", ["Survival_Status", "IDH1", "MGMT", "GTR_over90percent"]),
        "UCSF-PDGM": print_raw_inspection(uc_raw, "UCSF-PDGM", [
            "WHO CNS Grade", "Final pathologic diagnosis (WHO 2021)", "IDH", "MGMT status", "EOR", "1-dead 0-alive"]),
    }}
    up_raw_suffix = up_raw["ID"].str.extract(r"_(\d+)$")[0].value_counts()
    print(f"\nUPenn scan suffix counts: {up_raw_suffix.to_dict()}")

    up, up_log = harmonize_upenn(up_raw)
    uc, uc_log = harmonize_ucsf(uc_raw)
    assert_patient_disjoint(up["patient_id"], uc["patient_id"])
    PROC.mkdir(parents=True, exist_ok=True)
    up.to_parquet(PROC / "upenn_clinical_clean.parquet", index=False)
    uc.to_parquet(PROC / "ucsf_clinical_clean.parquet", index=False)
    audit["consort"] = {"UPenn-GBM": up_log, "UCSF-PDGM": uc_log}
    audit["patient_overlap_check"] = "PASSED"
    audit["notes"] = ["UPenn file has no WHO grade/diagnosis column: GBM grade 4 assumed from dataset design only.",
                      "UPenn non-deceased os_days taken from Survival_Censor; 'Deceased - uncertain date of death' excluded."]
    (P01 / "reports").mkdir(exist_ok=True)
    (P01 / "reports/clinical_consort_audit.json").write_text(json.dumps(audit, indent=2, default=str))

    # ---------------- summary
    steps = [("Initial rows", "initial_rows"), ("Baseline only", "n_baseline_only"),
             ("IDH-wt GBM", "n_idh_wildtype_gbm"), ("Valid OS & vital", "n_valid_os_vital"),
             ("Eligible 12m endpoint", "n_eligible_12m")]
    print("\n=== CONSORT ATTRITION ===")
    print(f"{'Step':<24}{'UPenn-GBM':>12}{'UCSF-PDGM':>12}")
    for lab, k in steps:
        print(f"{lab:<24}{up_log[k]:>12}{uc_log[k]:>12}")
    print("\nExclusion detail:")
    for k in ("excluded_idh_nos_nec_or_na", "excluded_idh_mutated", "excluded_grade_2_3",
              "excluded_missing_or_ambiguous_os_or_vital", "censored_before_365d"):
        print(f"  {k:<44}{str(up_log.get(k, '-')):>8}{str(uc_log.get(k, '-')):>8}")
    print("\n=== FINAL COHORTS ===")
    print(f"{'':<24}{'UPenn-GBM':>12}{'UCSF-PDGM':>12}")
    for lab, fn in (("N", lambda L: L["n_eligible_12m"]), ("12m deaths", lambda L: L["mortality_12m_events"]),
                    ("12m mortality (%)", lambda L: L["mortality_12m_rate_pct"]),
                    ("Median OS (days)", lambda L: L["median_os_days"])):
        print(f"{lab:<24}{fn(up_log):>12}{fn(uc_log):>12}")
    for c in ("age", "sex", "mgmt_status", "eor_gtr"):
        print(f"{'missing % ' + c:<24}{up_log['missingness_pct'][c]:>12}{uc_log['missingness_pct'][c]:>12}")
    print(f"\nWritten: {PROC}/[upenn|ucsf]_clinical_clean.parquet, reports/clinical_consort_audit.json")


if __name__ == "__main__":
    main()
