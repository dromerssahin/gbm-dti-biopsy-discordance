# Peritumoral structural MRI–DTI discordance in glioblastoma

## Study question

In patients with baseline IDH-wildtype glioblastoma, do radial gradients of structural MRI–DTI discordance add prognostic information for overall survival and 12-month mortality beyond clinical, volumetric, and conventional radiomic predictors? The study develops models on UPENN-GBM and assesses transport to UCSF-PDGM overall and by prior-biopsy status. It compares scalar diffusion measures, compartment radiomics, and radial intermodality discordance.

## Authors

- **Omer Selcuk Sahin, MD** · ORCID [0000-0003-2378-9537](https://orcid.org/0000-0003-2378-9537) · `omerselcuk.sahin@saglik.gov.tr`
- **Hakan Yakupoglu, MD** · ORCID [0000-0003-4273-9025](https://orcid.org/0000-0003-4273-9025) · `hakan.yakupoglu1@saglik.gov.tr`

Department of Neurosurgery, Ankara Etlik City Hospital, 06170 Ankara, Turkey

## Datasets

- UPENN-GBM v2. Obtain the NIfTI structural and scalar diffusion archives, manual and automated segmentations, and clinical metadata v2.1. [TCIA collection and downloads](https://www.cancerimagingarchive.net/collection/upenn-gbm/) · [Dataset DOI](https://doi.org/10.7937/TCIA.709X-DN49)
- UCSF-PDGM. Obtain preoperative multiparametric NIfTI files, segmentations, and metadata v5. [TCIA collection and downloads](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/)

## Reproduce the analysis

Run from the repository root. Place the metadata CSVs in `projects/p01_gbm_peritumoral/data/raw/` as `UPENN-GBM_clinical_info_v2.1.csv` and `UCSF-PDGM-metadata_v5.csv`. Unpack the UPENN bundle so that `images_structural`, `images_DTI`, `images_segm` and `automated_segm` sit beneath `UPENN_NIFTI_ROOT`. Unpack UCSF so that per-subject directories sit under the path passed to `--nifti-dir`. Adjust the paths below to match your downloads.

```bash
uv sync --locked --no-install-project
p01=projects/p01_gbm_peritumoral
export UPENN_NIFTI_ROOT="$p01/data/raw/upenn/NIfTI-files"
uv run --no-sync python "$p01/src/harmonize_clinical.py"
uv run --no-sync python "$p01/src/phase0_l1h1_audit.py"
uv run --no-sync python "$p01/src/extract_l1h1_cohort.py" --cohort upenn \
  --nifti-dir "$UPENN_NIFTI_ROOT" \
  --clinical-parquet "$p01/data/processed/upenn_clinical_clean.parquet" \
  --output-dir "$p01/data/processed" --run-icc-audit
uv run --no-sync python "$p01/src/phase3a_upenn_cv_and_freeze.py"
uv run --no-sync python "$p01/src/phase3a_m3_signal_diagnostic.py"
uv run --no-sync python "$p01/src/phase3a_supplement_freeze.py"
uv run --no-sync python "$p01/src/extract_l1h1_cohort.py" --cohort ucsf \
  --nifti-dir "$p01/data/raw/ucsf" \
  --clinical-parquet "$p01/data/processed/ucsf_clinical_clean.parquet" \
  --output-dir "$p01/data/processed"
uv run --no-sync python "$p01/src/phase3b_locked_ucsf_validation.py"
uv run --no-sync python "$p01/src/phase4_build_publication_bundle.py"
uv run --no-sync python -m scripts.posthoc_m2_vs_m0_audit
uv run --no-sync python -m scripts.generate_figures_world_neurosurgery_v3
uv run --no-sync python -m scripts.r1_sensitivity_a1_a3
uv run --no-sync python -m scripts.r1_sensitivity_a4_preop
```

### Round 1 revision sensitivity analyses

The revision sensitivity scripts reproduce the case-mix-adjusted prior-biopsy interaction and EOR-stratified audits (`A1`), `<365`-day censoring comparison and marginal Kaplan–Meier IPCW 12-month sensitivity (`A2`), 1,000-resample decision-curve net-benefit bootstrap CIs and 500-resample Control 1 patient-level bootstrap (`A3`), and the six-tier strictly preoperative (no-EOR) sensitivity pipeline (`A4`). Aggregate cohort- and model-level JSON reference outputs and SHA-256 checksums are archived in [reports/reference/r1_sensitivity/](reports/reference/r1_sensitivity/).

## Physics and IBSI lock

The radial operators measure native 3D physical distances of 0–5, 5–10, 10–15, and >15 mm inside the edema mask, with a 50-voxel support threshold. Concordance and discordance are derived from FLAIR or contrast-enhanced T1 paired with scalar FA, MD, AD or RD. The [compartment-radiomics configurations](configs/) use 1 mm isotropic resampling, with separate intensity scaling and discretization for structural MRI, FA, and diffusivity maps. Preprocessing, feature selection, and risk cut points are fitted on UPENN-GBM.

The public Cox parameters reproduce log-risk scores. Absolute survival curves and censoring-adjusted validation require the local development pipeline because the source baselines retain event times.

## Frozen models and aggregate results

The [model index](models/frozen_model_parameters.json) links to one JSON record per fitted estimator. The records include input feature order where available, fitted preprocessing, selected hyperparameters, linear coefficients and intercepts, and references to the native tree representations. `models/sha256_manifest.json` records both release-file checksums and source model digests. Verify the public files from the repository root.

```bash
(cd models && sha256sum -c SHA256SUMS)
```

The [reference summaries](reports/reference/) contain only cohort- and model-level results. The CLI above regenerates local fits, detailed QC, predictions, and figures from publisher downloads. Those workflows use locally generated model files with the original pipeline classes. Keep the local data and generated outputs in the ignored paths.

## Repository layout

```text
.
├── configs/                  Extraction settings
├── core/                     Analysis and modeling primitives
├── models/                   Frozen JSON parameters and SHA-256 manifest
├── reports/reference/        Aggregate reference results (initial + Round 1 sensitivity)
├── scripts/                  Figure generation, model export, and Round 1 sensitivity scripts
├── projects/p01_gbm_peritumoral/src/  Pipeline entry points
├── pyproject.toml            Python 3.11 dependencies
├── uv.lock                   Pinned study environment
└── LICENSE                   Apache-2.0
```

Code is licensed under [Apache-2.0](LICENSE). Each dataset is governed by the terms on its publisher's download page.
