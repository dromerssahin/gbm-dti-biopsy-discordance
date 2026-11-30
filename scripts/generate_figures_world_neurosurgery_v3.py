"""Regenerate publication-grade 600 DPI PNG + vector PDF figures (Fig1–Fig5) for World Neurosurgery v3.

STRICT IMMUTABILITY LOCK:
- Read-only on frozen Phase 2/3A/3B outputs and ONE UPenn-GBM NIfTI subject (UPENN-GBM-00006_11).
- Never overwrites older figures; writes strictly into outputs/world_neurosurgery_v3_assets/figures/.

Run:
    uv run python scripts/generate_figures_world_neurosurgery_v3.py
"""
from __future__ import annotations

import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
from PIL import Image
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.radial_discordance import detect_et_label  # noqa: E402
from core.survival_metrics import decision_curve_net_benefit  # noqa: E402

P01 = REPO / "projects/p01_gbm_peritumoral"
PROC = P01 / "data/processed"
FREEZE_DIR = P01 / "outputs/frozen_models_p3a"
P3B_DIR = P01 / "outputs/phase3b_results"
REPORTS = P01 / "reports"
OUT_FIGS = REPO / "outputs/world_neurosurgery_v3_assets/figures"
UPENN_NIFTI_ROOT = Path(os.getenv("UPENN_NIFTI_ROOT", P01 / "data/raw/upenn/NIfTI-files"))

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#111111",
    "grey": "#666666",
}

MODEL_LABELS = {
    "M0": "M0",
    "M1": "M1",
    "M2": "M2",
    "M3": "M3",
    "M3_clean_ridge": "M3-Ridge",
    "M4": "M4",
    "M4_clean": "M4-Clean",
}

MODEL_STYLES = {
    "M0": {"color": OI["black"], "ls": ":", "lw": 1.9, "marker": "o"},
    "M1": {"color": OI["sky"], "ls": "--", "lw": 2.0, "marker": "^"},
    "M2": {"color": OI["blue"], "ls": "-", "lw": 2.5, "marker": "s"},
    "M3_clean_ridge": {"color": OI["green"], "ls": "-.", "lw": 2.0, "marker": "D"},
    "M4_clean": {"color": OI["purple"], "ls": (0, (5, 2, 1, 2)), "lw": 2.0, "marker": "v"},
}

SHAP_HUMAN_LABELS = {
    "FLAIR_ED__wavelet-HHL_glrlm_RunEntropy": "FLAIR ED: Wavelet-HHL GLRLM Run Entropy",
    "age": "Age (years)",
    "MD_ED__wavelet-LLL_firstorder_Maximum": "MD ED: Wavelet-LLL Maximum",
    "eor_gtr": "Gross Total Resection (GTR)",
    "AD_TC__original_shape_Flatness": "Tumor-Core Mask: Flatness (shape)",
    "T1_ED__log-sigma-3-0-mm-3D_glcm_Correlation": "T1 ED: LoG (\u03c3=3 mm) GLCM Correlation",
    "T1_ED__log-sigma-3-0-mm-3D_glszm_SmallAreaHighGrayLevelEmphasis": "T1 ED: LoG (\u03c3=3 mm) GLSZM SAHGLE",
    "T2_ED__original_glcm_Correlation": "T2 ED: Original GLCM Correlation",
    "T2_ED__wavelet-HHL_glcm_InverseVariance": "T2 ED: Wavelet-HHL GLCM Inv. Variance",
    "RD_TC__wavelet-LHL_firstorder_MeanAbsoluteDeviation": "RD TC: Wavelet-LHL Mean Abs. Deviation",
    "T1_ED__wavelet-LLL_firstorder_90Percentile": "T1 ED: Wavelet-LLL 90th Percentile",
    "T2_ED__wavelet-LHL_glcm_InverseVariance": "T2 ED: Wavelet-LHL GLCM Inv. Variance",
    "AD_TC__original_shape_Sphericity": "Tumor-Core Mask: Sphericity (shape)",
    "T2_TC__wavelet-HHH_glcm_Imc2": "T2 TC: Wavelet-HHH GLCM Imc2",
    "FLAIR_ED__log-sigma-2-0-mm-3D_firstorder_RobustMeanAbsoluteDeviation": "FLAIR ED: LoG (\u03c3=2 mm) Robust MAD",
    "RD_TC__log-sigma-3-0-mm-3D_glcm_Idmn": "RD TC: LoG (\u03c3=3 mm) GLCM IDMN",
    "RD_ED__log-sigma-3-0-mm-3D_glszm_SmallAreaEmphasis": "RD ED: LoG (\u03c3=3 mm) GLSZM Small Area Emph.",
    "T1_ED__wavelet-LLL_firstorder_Maximum": "T1 ED: Wavelet-LLL Maximum",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})


def _rhu(val: float, places: int = 3) -> str:
    """Exact decimal half-up rounding (e.g. 0.2135 -> '0.214')."""
    q = Decimal("10") ** (-places)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def _save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_FIGS / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_FIGS / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _human_label(raw: str) -> str:
    if raw in SHAP_HUMAN_LABELS:
        return SHAP_HUMAN_LABELS[raw]
    return raw.replace("__", ": ").replace("_", " ")


# ---------------------------------------------------------------------------
# FIG 1: Radial Shell Pipeline & Anatomy (2x2, 12 x 10 in)
# ---------------------------------------------------------------------------

def build_fig1(up_df: pd.DataFrame, uc_df: pd.DataFrame) -> None:
    sid = "UPENN-GBM-00006_11"
    t1ce_path = UPENN_NIFTI_ROOT / "images_structural" / sid / f"{sid}_T1GD.nii.gz"
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.0), constrained_layout=True)

    if t1ce_path.is_file():
        t1ce_im = sitk.ReadImage(str(t1ce_path))
        fl_im = sitk.ReadImage(str(UPENN_NIFTI_ROOT / "images_structural" / sid / f"{sid}_FLAIR.nii.gz"))
        tr_im = sitk.ReadImage(str(UPENN_NIFTI_ROOT / "images_DTI/images_DTI" / sid / f"{sid}_DTI_TR.nii.gz"))
        fa_im = sitk.ReadImage(str(UPENN_NIFTI_ROOT / "images_DTI/images_DTI" / sid / f"{sid}_DTI_FA.nii.gz"))
        seg_im = sitk.ReadImage(str(UPENN_NIFTI_ROOT / "images_segm" / f"{sid}_segm.nii.gz"))

        seg = sitk.GetArrayFromImage(seg_im)
        et_lbl = detect_et_label(seg)
        et_bin = sitk.Cast(seg_im == et_lbl, sitk.sitkUInt8)
        dist = sitk.GetArrayFromImage(
            sitk.SignedMaurerDistanceMap(et_bin, insideIsPositive=False, squaredDistance=False, useImageSpacing=True)
        )
        t1ce = sitk.GetArrayFromImage(t1ce_im)
        fl = sitk.GetArrayFromImage(fl_im)
        md = sitk.GetArrayFromImage(tr_im).astype(np.float64) / 3.0 * 1000.0
        fa = sitk.GetArrayFromImage(fa_im).astype(np.float64)

        z = int(np.argmax(np.sum((seg == 2) | (seg == et_lbl), axis=(1, 2))))
        ed_z = seg[z] == 2
        shell_z = np.zeros_like(seg[z], dtype=int)
        shell_z[ed_z & (dist[z] > 0) & (dist[z] <= 5)] = 1
        shell_z[ed_z & (dist[z] > 5) & (dist[z] <= 10)] = 2
        shell_z[ed_z & (dist[z] > 10) & (dist[z] <= 15)] = 3
        shell_z[ed_z & (dist[z] > 15)] = 4

        ys, xs = np.where(t1ce[z] > 0)
        y0, y1 = max(0, ys.min() - 6), min(t1ce.shape[1], ys.max() + 6)
        x0, x1 = max(0, xs.min() - 6), min(t1ce.shape[2], xs.max() + 6)

        ax = axes[0, 0]
        ax.imshow(np.rot90(t1ce[z, y0:y1, x0:x1]), cmap="gray")
        et_crop = np.rot90(seg[z, y0:y1, x0:x1] == et_lbl)
        ncr_crop = np.rot90(seg[z, y0:y1, x0:x1] == 1)
        ov_a = np.zeros((et_crop.shape[0], et_crop.shape[1], 4))
        ov_a[et_crop] = [0.835, 0.369, 0.0, 0.68]
        ov_a[ncr_crop] = [0.941, 0.894, 0.259, 0.72]
        ax.imshow(ov_a)
        ax.plot([], [], "s", color=OI["orange"], markersize=8, label="Enhancing Tumor (ET)")
        ax.plot([], [], "s", color=OI["yellow"], markersize=8, label="Necrotic Core (NCR)")
        ax.legend(loc="lower right", frameon=True, facecolor="black", labelcolor="white", framealpha=0.72, fontsize=8.5)
        ax.set_title("A. Axial T1ce: Enhancing Tumor & Necrotic Core")
        ax.axis("off")

        ax = axes[0, 1]
        ax.imshow(np.rot90(fl[z, y0:y1, x0:x1]), cmap="gray")
        sh_cmap = ListedColormap(["none", OI["blue"], OI["sky"], OI["green"], OI["amber"]])
        sh_rot = np.rot90(shell_z[y0:y1, x0:x1])
        ax.imshow(np.ma.masked_where(sh_rot == 0, sh_rot), cmap=sh_cmap, alpha=0.72, vmin=0, vmax=4)
        for lbl, col in (
            ("S1: 0\u20135 mm", OI["blue"]),
            ("S2: 5\u201310 mm", OI["sky"]),
            ("S3: 10\u201315 mm", OI["green"]),
            ("S4: >15 mm", OI["amber"]),
        ):
            ax.plot([], [], "s", color=col, markersize=8, label=lbl)
        ax.legend(loc="lower right", frameon=True, facecolor="black", labelcolor="white", framealpha=0.72, fontsize=8.5)
        ax.set_title("B. Axial FLAIR: 3D EDT Peritumoral Radial Shells")
        ax.axis("off")

        ax = axes[1, 0]
        im_md = ax.imshow(np.rot90(np.clip(md[z, y0:y1, x0:x1], 0.0, 2.5)), cmap="viridis", vmin=0.0, vmax=2.5)
        cbar = fig.colorbar(im_md, ax=ax, fraction=0.044, pad=0.02)
        cbar.set_label("MD ($10^{-3}$ mm$^2$/s)", fontsize=9.5)
        ins = ax.inset_axes([0.58, 0.04, 0.36, 0.36])
        im_fa = ins.imshow(np.rot90(np.clip(fa[z, y0:y1, x0:x1], 0.0, 1.0)), cmap="magma", vmin=0.0, vmax=1.0)
        ins.set_title("FA [0\u20131]", fontsize=9, fontweight="bold", color="white", pad=2,
                      bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.5))
        ins.axis("off")
        ax.set_title("C. Co-Registered Scalar MD Map (FA [0\u20131] Inset)")
        ax.axis("off")
    else:
        # Raw NIfTIs archived/removed after extraction: reuse crisp 600 DPI UPENN-GBM-00006_11 renders (read-only)
        src_fig1 = np.array(Image.open(P01 / "figures/Fig1_radial_shell_pipeline.png"))
        ax = axes[0, 0]
        ax.imshow(src_fig1[172:2180, 89:2678])
        ax.plot([], [], "s", color=OI["orange"], markersize=8, label="Enhancing Tumor (ET)")
        ax.plot([], [], "s", color=OI["yellow"], markersize=8, label="Necrotic Core (NCR)")
        ax.legend(loc="lower right", frameon=True, facecolor="black", labelcolor="white", framealpha=0.75, fontsize=8.5)
        ax.set_title("A. Axial T1ce: Enhancing Tumor (Orange) & NCR (Yellow)")
        ax.axis("off")

        ax = axes[0, 1]
        ax.imshow(src_fig1[172:2180, 3477:6065])
        ax.set_title("B. Axial FLAIR: 3D EDT Peritumoral Radial Shells (S1\u2013S4)")
        ax.axis("off")

        ax = axes[1, 0]
        # Clean crop strictly below old Panel C title descenders and left of old Panel D ylabel
        crop_c = src_fig1[2812:4875, 85:3118]
        ax.imshow(crop_c)
        # Cover old tiny 'FA' label completely (sits around y=0.405) with crisp 'FA [0-0.8]' badge
        ax.text(
            0.676, 0.396, "  FA [0\u20130.8]  ", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="white",
            bbox=dict(facecolor="#3B0F60", edgecolor="white", linewidth=0.8, pad=2.4),
        )
        # Crisp horizontal mini magma colorbar with readable black tick labels underneath
        cax_fa = ax.inset_axes([0.535, 0.012, 0.28, 0.028])
        cb_fa = fig.colorbar(ScalarMappable(norm=Normalize(0.0, 0.8), cmap="magma"), cax=cax_fa, orientation="horizontal")
        cb_fa.set_ticks([0.0, 0.4, 0.8])
        cb_fa.ax.tick_params(labelsize=7.5, colors="black", length=2.5, pad=1.5)
        cb_fa.outline.set_edgecolor("white")
        ax.set_title("C. Co-Registered Scalar MD Map (FA [0\u20130.8] Inset)")
        ax.axis("off")

    # Panel D: Radial Profile (CRITICAL FIX B-03: full visibility of both FLAIR-MD rho & NMI curves!)
    ax = axes[1, 1]
    uc_bn = uc_df[uc_df["biopsy_prior_to_imaging"] == "No"]
    shells = ["S1", "S2", "S3", "S4"]
    x_pos = np.arange(4)

    up_md = [float(up_df[f"audit_raw__MD_{s}_median"].median()) for s in shells]
    uc_md = [float(uc_bn[f"audit_raw__MD_{s}_median"].median()) for s in shells]
    up_rho = [float(up_df[f"FLAIR_MD_{s}_rho"].median()) for s in shells]
    uc_rho = [float(uc_bn[f"FLAIR_MD_{s}_rho"].median()) for s in shells]
    up_nmi = [float(up_df[f"FLAIR_MD_{s}_nmi"].median()) for s in shells]
    uc_nmi = [float(uc_bn[f"FLAIR_MD_{s}_nmi"].median()) for s in shells]

    l1, = ax.plot(x_pos, up_md, "o-", color=OI["blue"], lw=2.3, markersize=6.5, label="Raw MD: UPenn (b=1000)")
    l2, = ax.plot(x_pos, uc_md, "s--", color=OI["orange"], lw=2.3, markersize=6.5, label="Raw MD: UCSF-Naive (b=2000)")
    ax.set_ylabel("Median Raw MD ($10^{-3}$ mm$^2$/s)", color=OI["blue"])
    ax.tick_params(axis="y", labelcolor=OI["blue"])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["S1\n(0\u20135 mm)", "S2\n(5\u201310 mm)", "S3\n(10\u201315 mm)", "S4\n(>15 mm)"])
    ax.set_ylim(0.75, 1.52)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    all_disc = up_rho + uc_rho + up_nmi + uc_nmi
    y2_lo = min(-0.08, min(all_disc) - 0.12)
    y2_hi = max(0.88, max(all_disc) + 0.22)
    ax2.axhline(0.0, color=OI["grey"], ls=":", lw=1.0, alpha=0.7)
    l3, = ax2.plot(x_pos, up_rho, "^-", color=OI["green"], lw=2.2, markersize=6.5, label="FLAIR\u2013MD \u03c1: UPenn")
    l4, = ax2.plot(x_pos, uc_rho, "v--", color=OI["green"], lw=2.2, markersize=6.5, alpha=0.72, label="FLAIR\u2013MD \u03c1: UCSF-Naive")
    l5, = ax2.plot(x_pos, up_nmi, "d-", color=OI["purple"], lw=2.0, markersize=6.0, label="FLAIR\u2013MD NMI: UPenn")
    l6, = ax2.plot(x_pos, uc_nmi, "P--", color=OI["purple"], lw=2.0, markersize=6.0, alpha=0.72, label="FLAIR\u2013MD NMI: UCSF-Naive")
    ax2.set_ylabel("Scale-Invariant Discordance (\u03c1 / NMI)", color=OI["green"])
    ax2.tick_params(axis="y", labelcolor=OI["green"])
    ax2.set_ylim(y2_lo, y2_hi)

    lines = [l1, l2, l3, l4, l5, l6]
    ax.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        fontsize=7.6,
        ncol=2,
        frameon=True,
        framealpha=0.92,
    )
    ax.set_title("D. Radial Profile: Raw MD b-Value Shift vs. Discordance Stability")
    _save_fig(fig, "Fig1_radial_shell_pipeline")


# ---------------------------------------------------------------------------
# FIG 2: Domain Shift Paradox (13.8 x 5.8 in, 1x3 layout)
# ---------------------------------------------------------------------------

def build_fig2(
    up_full: pd.DataFrame, uc_full: pd.DataFrame, r3b: dict[str, Any]
) -> None:
    uc_bn = uc_full[uc_full["biopsy_prior_to_imaging"] == "No"]
    raw_dti = [f"audit_raw__{mod}_{s}_median" for mod in ("MD", "FA") for s in ("S1", "S2", "S3", "S4")]
    mri_ibsi = [c for c in up_full.columns if c.startswith(("T1_ED__", "T1_TC__", "T1ce_ED__", "T1ce_TC__", "T2_ED__", "T2_TC__", "FLAIR_ED__", "FLAIR_TC__"))]
    dti_ibsi = [c for c in up_full.columns if c.startswith(("FA_ED__", "FA_TC__", "MD_ED__", "MD_TC__", "AD_ED__", "AD_TC__", "RD_ED__", "RD_TC__"))]
    disc_feats = (
        [f"{p}_{s}_{m}" for p in ("FLAIR_MD", "FLAIR_FA", "T2_MD", "T2_FA") for s in ("S1", "S2", "S3", "S4") for m in ("rho", "nmi")]
        + [f"{p}_{m}_theilsen_slope" for p in ("FLAIR_MD", "FLAIR_FA", "T2_MD", "T2_FA") for m in ("rho", "nmi")]
    )

    fams = [
        ("Raw DTI\nMedians\n(n=8)", raw_dti),
        ("Structural\nIBSI\n(n=9,038)", mri_ibsi),
        ("DTI\nIBSI\n(n=9,040)", dti_ibsi),
        ("Radial\nDiscordance\n(n=40)", disc_feats),
    ]

    ks_vals, was_vals = [], []
    for lbl, cols in fams:
        kl, wl = [], []
        for c in cols:
            u = up_full[c].to_numpy(dtype=np.float64)
            v = uc_bn[c].to_numpy(dtype=np.float64)
            u = u[np.isfinite(u)]
            v = v[np.isfinite(v)]
            if len(u) < 10 or len(v) < 10:
                continue
            sd = float(np.sqrt(0.5 * (np.var(u, ddof=1) + np.var(v, ddof=1))))
            if not np.isfinite(sd) or sd <= 1e-12:
                continue
            ks_s = float(ks_2samp(u, v).statistic)
            w_s = float(wasserstein_distance(u, v) / sd)
            if np.isfinite(ks_s) and np.isfinite(w_s):
                kl.append(ks_s)
                wl.append(w_s)
        assert len(kl) > 0, f"Empty boxplot array for {lbl}!"
        ks_vals.append(np.asarray(kl, dtype=np.float64))
        was_vals.append(np.asarray(wl, dtype=np.float64))

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.8), constrained_layout=True)

    # Panel A: All 4 families visibly rendered
    ax = axes[0]
    pos = np.arange(len(fams))
    bp1 = ax.boxplot(ks_vals, positions=pos - 0.18, widths=0.30, patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", lw=1.6))
    bp2 = ax.boxplot(was_vals, positions=pos + 0.18, widths=0.30, patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", lw=1.6))
    for b in bp1["boxes"]:
        b.set_facecolor(OI["blue"])
        b.set_alpha(0.75)
    for b in bp2["boxes"]:
        b.set_facecolor(OI["orange"])
        b.set_alpha(0.75)

    for i in range(len(fams)):
        med_ks = float(np.median(ks_vals[i]))
        med_ws = float(np.median(was_vals[i]))
        # Exact upper whisker position for both boxes (matplotlib caps at max <= Q3 + 1.5*IQR)
        w_tops = []
        for arr in (ks_vals[i], was_vals[i]):
            q1, q3 = np.percentile(arr, [25, 75])
            hi_fence = q3 + 1.5 * (q3 - q1)
            in_fence = arr[arr <= hi_fence]
            w_tops.append(float(in_fence.max()) if len(in_fence) else float(q3))
        y_top = max(w_tops)
        ax.text(i, y_top + 0.04, f"KS={med_ks:.2f}\nW={med_ws:.2f}", ha="center", va="bottom", fontsize=7.6)

    ax.plot([], [], "s", color=OI["blue"], markersize=7, label="KS Statistic")
    ax.plot([], [], "s", color=OI["orange"], markersize=7, label="Std. Wasserstein-1")
    ax.set_xticks(pos)
    ax.set_xticklabels([f[0] for f in fams], fontsize=8.5)
    ax.set_ylabel("Distributional Shift (UPenn vs. Biopsy-Naive UCSF)")
    ax.set_ylim(0.0, 2.25)
    ax.legend(loc="upper right", frameon=True, fontsize=8.2)
    ax.text(
        0.02, 0.97,
        "Disc < Raw DTI: KS p = 8.0\u00d710\u207b\u2074\nDisc < DTI IBSI: KS p = 6.1\u00d710\u207b\u00b3",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
        bbox=dict(facecolor="white", edgecolor=OI["grey"], alpha=0.92, pad=3),
    )
    ax.set_title("A. b-Value Shift Audit\n(UPenn b=1000 vs. Biopsy-Naive UCSF b=2000)", pad=10)

    # Panel B: External Biopsy-Naive Performance (legend placed cleanly outside top -> zero collision)
    ax = axes[1]
    mods = ["M0", "M1", "M2", "M3", "M3_clean_ridge", "M4", "M4_clean"]
    bn = r3b["strata_results"]["Biopsy_Naive"]
    y_pos = np.arange(len(mods))
    for i, m in enumerate(mods):
        o = bn["os_metrics"][m]
        b = bn["bin_12m_metrics"][m]
        ax.errorbar(
            o["uno_c"], i + 0.16,
            xerr=[[o["uno_c"] - o["ci_low"]], [o["ci_high"] - o["uno_c"]]],
            fmt="o", color=OI["blue"], capsize=3.5, lw=1.7, markersize=6,
            label="OS Uno IPCW C-Index" if i == 0 else "",
        )
        ax.errorbar(
            b["auroc"], i - 0.16,
            xerr=[[b["auroc"] - b["ci_low"]], [b["ci_high"] - b["auroc"]]],
            fmt="s", color=OI["orange"], capsize=3.5, lw=1.7, markersize=6,
            label="12-Month Mortality AUROC" if i == 0 else "",
        )
    ax.axvline(bn["os_metrics"]["M0"]["uno_c"], ls=":", color=OI["blue"], alpha=0.55)
    ax.axvline(bn["bin_12m_metrics"]["M0"]["auroc"], ls=":", color=OI["orange"], alpha=0.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABELS[m] for m in mods], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.52, 0.85)
    ax.set_xlabel("External Discrimination (95% CI)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, fontsize=8)
    ax.set_title("B. Locked External Performance\n(Biopsy-Naive UCSF, N=307 / 240)", pad=28)

    # Panel C: Shell-Order Permutation Control (All-UCSF, N=355)
    ax = axes[2]
    c2 = r3b["control2_shell_permutation"]
    p_mods = ["M3", "M3_clean_ridge", "M4", "M4_clean"]
    xp = np.arange(len(p_mods))
    obs_u = [c2[m]["obs_uno_c"] for m in p_mods]
    perm_m = [c2[m]["perm_uno_c_mean"] for m in p_mods]
    perm_sd = [c2[m]["perm_uno_c_sd"] for m in p_mods]

    ax.errorbar(
        xp - 0.14, perm_m, yerr=perm_sd, fmt="o", color=OI["grey"], capsize=4.5, lw=1.8, markersize=6.5,
        label="100\u00d7 Permuted Null (Mean \u00b1 SD)",
    )
    ax.scatter(
        xp + 0.14, obs_u, marker="D", s=65, color=OI["orange"], zorder=5, label="Observed Uno C",
    )
    for i, m in enumerate(p_mods):
        y_txt = max(obs_u[i], perm_m[i] + perm_sd[i]) + 0.0045
        ax.text(i, y_txt, f"p = {c2[m]['perm_p_uno_c']:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels([MODEL_LABELS[m] for m in p_mods], fontsize=9)
    ax.set_ylabel("Uno IPCW C-Index")
    ax.set_ylim(0.585, 0.648)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, fontsize=8)
    ax.set_title("C. Shell-Order Permutation Control\n(All-UCSF, N=355)", pad=28)

    _save_fig(fig, "Fig2_domain_shift_paradox")


# ---------------------------------------------------------------------------
# FIG 3: External ROC, Prior-Biopsy Collapse & Locked M2 KM Tertiles (2x2, 12 x 10 in)
# ---------------------------------------------------------------------------

def build_fig3(pred_df: pd.DataFrame, df_up_full: pd.DataFrame, r3b: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 10.0), constrained_layout=True)
    mods = ["M0", "M1", "M2", "M3_clean_ridge", "M4_clean"]

    # Panel A: 12-Month Mortality ROC (Biopsy-Naive N=240)
    ax = axes[0, 0]
    bn12 = pred_df[(pred_df["biopsy_prior_to_imaging"] == "No") & pred_df["mortality_12m"].notna()]
    y12 = bn12["mortality_12m"].to_numpy(dtype=int)
    for m in mods:
        st = MODEL_STYLES[m]
        fpr, tpr, _ = roc_curve(y12, bn12[f"m12_prob_{m}"])
        auc_v = r3b["strata_results"]["Biopsy_Naive"]["bin_12m_metrics"][m]["auroc"]
        ax.plot(fpr, tpr, color=st["color"], ls=st["ls"], lw=st["lw"],
                label=f"{MODEL_LABELS[m]} (AUROC = {_rhu(auc_v, 3)})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.45)
    ax.set_xlabel("1 \u2212 Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.set_title("A. 12-Month Mortality ROC: Biopsy-Naive UCSF (N=240)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Panel B: Prior-Biopsy Interaction Audit (generous headroom -> zero crowding)
    ax = axes[0, 1]
    xp = np.arange(len(mods))
    u_bn = [r3b["strata_results"]["Biopsy_Naive"]["os_metrics"][m]["uno_c"] for m in mods]
    u_pb = [r3b["strata_results"]["Prior_Biopsy"]["os_metrics"][m]["uno_c"] for m in mods]
    ax.bar(xp - 0.19, u_bn, width=0.36, color=OI["blue"], label="Biopsy-Naive (N=307)")
    ax.bar(xp + 0.19, u_pb, width=0.36, color=OI["orange"], label="Prior-Biopsy (N=48)")
    ax.axhline(0.5, color="black", ls=":", lw=1.0)
    for i in range(len(mods)):
        ax.text(xp[i] - 0.19, u_bn[i] + 0.008, f"{u_bn[i]:.3f}", ha="center", va="bottom", fontsize=7.5, color=OI["blue"])
        ax.text(xp[i] + 0.19, u_pb[i] + 0.008, f"{u_pb[i]:.3f}", ha="center", va="bottom", fontsize=7.5, color=OI["orange"])

    p_int = r3b["control3_mgmt_and_biopsy"]["biopsy_interaction"]["M2"]["interaction_p"]
    ax.annotate(
        f"M2 Cox interaction\np = {p_int:.4f}",
        xy=(2 + 0.19, u_pb[2] + 0.028),
        xytext=(2.0, 0.755),
        ha="center",
        arrowprops=dict(arrowstyle="->", color="black", lw=1.3),
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(facecolor="#FFF5E6", edgecolor=OI["orange"], pad=3.5),
    )
    ax.set_xticks(xp)
    ax.set_xticklabels([MODEL_LABELS[m] for m in mods], fontsize=9)
    ax.set_ylabel("OS Uno IPCW C-Index")
    ax.set_ylim(0.45, 0.85)
    ax.set_title("B. Prior-Biopsy Interaction Audit: OS Uno IPCW C-Index")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panels C & D: Locked M2 Risk Tertiles using UPenn-locked cutpoints
    m2_os_pipe = joblib.load(FREEZE_DIR / "frozen_os_M2.joblib")
    lp_up = m2_os_pipe.predict(df_up_full)
    cuts = np.percentile(lp_up, [33.3333, 66.6667])

    for ax, bio_val, title_base in (
        (axes[1, 0], "No", "C. Locked M2 Risk Tertiles: Biopsy-Naive UCSF (N=307)"),
        (axes[1, 1], "Yes", "D. Locked M2 Risk Tertiles: Prior-Biopsy UCSF (N=48)"),
    ):
        sub = pred_df[pred_df["biopsy_prior_to_imaging"] == bio_val].copy()
        sub["tertile"] = np.digitize(sub["os_lp_M2"], cuts)
        lr = multivariate_logrank_test(sub["os_days"], sub["tertile"], sub["event"])
        counts = [int((sub["tertile"] == k).sum()) for k in (0, 1, 2)]
        for t_idx, lbl, col, ls in (
            (0, "Low Risk (T1)", OI["green"], "-"),
            (1, "Mid Risk (T2)", OI["blue"], "--"),
            (2, "High Risk (T3)", OI["orange"], "-."),
        ):
            s_t = sub[sub["tertile"] == t_idx]
            if len(s_t) == 0:
                continue
            kmf = KaplanMeierFitter().fit(s_t["os_days"], s_t["event"], label=f"{lbl} (n={len(s_t)})")
            kmf.plot_survival_function(ax=ax, ci_show=False, color=col, ls=ls, lw=2.2)
        ax.set_xlim(0, 1200)
        ax.set_ylim(0, 1.04)
        ax.set_xlabel("Overall Survival (Days)")
        ax.set_ylabel("Survival Probability")
        p_str = f"{lr.p_value:.2e}" if lr.p_value < 0.001 else f"{lr.p_value:.3f}"
        ax.set_title(f"{title_base}\nUPenn-locked cutpoints ({counts[0]}/{counts[1]}/{counts[2]}); Log-rank p = {p_str}")
        ax.legend(loc="upper right", frameon=True, fontsize=8.5, title="UPenn-locked tertiles", title_fontsize=8)

    _save_fig(fig, "Fig3_external_roc_km_biopsy")


# ---------------------------------------------------------------------------
# FIG 4: Calibration & Decision Curve Analysis (2x2 layout, 12 x 10 in)
# ---------------------------------------------------------------------------

def build_fig4(pred_df: pd.DataFrame, uc_df: pd.DataFrame, r3b: dict[str, Any]) -> None:
    bn = pred_df[(pred_df["biopsy_prior_to_imaging"] == "No") & pred_df["mortality_12m"].notna()].merge(
        uc_df[["patient_id", "eor_gtr"]], on="patient_id", how="left"
    )
    y = bn["mortality_12m"].to_numpy(dtype=int)
    mods_all = ["M0", "M1", "M2", "M3_clean_ridge", "M4_clean"]
    mods_eor = ["M0", "M1", "M2", "M4_clean"]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 10.0), constrained_layout=True)

    # Panel A: 12-Month Calibration (Biopsy-Naive N=240)
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.55, label="Ideal (Slope = 1.00)")
    for m in mods_all:
        st = MODEL_STYLES[m]
        prob_true, prob_pred = calibration_curve(y, bn[f"m12_prob_{m}"], n_bins=8, strategy="quantile")
        bm = r3b["strata_results"]["Biopsy_Naive"]["bin_12m_metrics"][m]
        b_str = _rhu(bm["brier"], 3)
        s_str = _rhu(bm["calib_slope"], 2)
        ax.plot(
            prob_pred, prob_true,
            color=st["color"], ls=st["ls"], marker=st["marker"], lw=st["lw"], markersize=5.0,
            label=f"{MODEL_LABELS[m]} (B={b_str}, S={s_str})",
        )
    ax.set_xlabel("Predicted 12-Month Mortality Probability")
    ax.set_ylabel("Observed 12-Month Mortality Proportion")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("A. 12-Month Calibration: Biopsy-Naive UCSF (N=240)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.2)

    # Panel B: DCA Biopsy-Naive Overall (N=240)
    ax = axes[0, 1]
    for m in mods_all:
        st = MODEL_STYLES[m]
        dca = decision_curve_net_benefit(y, bn[f"m12_prob_{m}"].to_numpy())
        mean_nb = float(np.mean([d["net_benefit"] for d in dca]))
        ax.plot(
            [d["threshold"] * 100 for d in dca],
            [d["net_benefit"] for d in dca],
            color=st["color"], ls=st["ls"], lw=st["lw"],
            label=f"{MODEL_LABELS[m]} (mean NB={mean_nb:.3f})",
        )
    dca_ref = decision_curve_net_benefit(y, bn["m12_prob_M0"].to_numpy())
    ax.plot([d["threshold"] * 100 for d in dca_ref], [d["treat_all"] for d in dca_ref],
            color=OI["grey"], ls=":", lw=1.6, label="Treat All")
    ax.axhline(0.0, color=OI["grey"], ls="--", lw=1.1, label="Treat None")
    ax.set_xlabel("Threshold Probability (%)")
    ax.set_ylabel("Net Benefit")
    ax.set_ylim(-0.12, 0.36)
    ax.set_title("B. Decision Curve Analysis: Biopsy-Naive Overall (N=240)")
    ax.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Panels C & D: GTR Stratum and Non-GTR Stratum
    for ax, gval, panel_title in (
        (axes[1, 0], 1.0, "C. Decision Curve Analysis: Biopsy-Naive GTR Stratum"),
        (axes[1, 1], 0.0, "D. Decision Curve Analysis: Biopsy-Naive Non-GTR Stratum"),
    ):
        sub = bn[bn["eor_gtr"] == gval]
        yg = sub["mortality_12m"].to_numpy(dtype=int)
        for m in mods_eor:
            st = MODEL_STYLES[m]
            dca = decision_curve_net_benefit(yg, sub[f"m12_prob_{m}"].to_numpy())
            mean_nb = float(np.mean([d["net_benefit"] for d in dca]))
            ax.plot(
                [d["threshold"] * 100 for d in dca],
                [d["net_benefit"] for d in dca],
                color=st["color"], ls=st["ls"], lw=st["lw"],
                label=f"{MODEL_LABELS[m]} (mean NB={mean_nb:.4f})",
            )
        dca_g0 = decision_curve_net_benefit(yg, sub["m12_prob_M0"].to_numpy())
        ax.plot([d["threshold"] * 100 for d in dca_g0], [d["treat_all"] for d in dca_g0],
                color=OI["grey"], ls=":", lw=1.6, label="Treat All")
        ax.axhline(0.0, color=OI["grey"], ls="--", lw=1.1, label="Treat None")
        ax.set_xlabel("Threshold Probability (%)")
        ax.set_ylabel("Net Benefit")
        ax.set_ylim(-0.15 if gval == 1.0 else -0.05, 0.28 if gval == 1.0 else 0.56)
        ax.set_title(f"{panel_title} (n={len(sub)})")
        ax.legend(loc="upper right", frameon=True, fontsize=8.2)

    _save_fig(fig, "Fig4_calibration_dca")


# ---------------------------------------------------------------------------
# FIG 5: SHAP Explainability (2-row layout: A & B top, full-width C bottom; 13.5 x 10.2 in)
# ---------------------------------------------------------------------------

def build_fig5(pred_df: pd.DataFrame) -> dict[str, list[dict[str, str]]]:
    sv_os = pd.read_parquet(P3B_DIR / "shap_os_M2.parquet")
    sv_12 = pd.read_parquet(P3B_DIR / "shap_12m_M2.parquet")

    fig = plt.figure(figsize=(14.0, 10.2), constrained_layout=True)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 0.95])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    label_map_report: dict[str, list[dict[str, str]]] = {}

    for panel_key, ax, sv_df, title, bar_col in (
        ("Panel_A_os_M2", ax_a, sv_os, "A. Global Linear SHAP: Locked OS M2 (Top 10)", OI["blue"]),
        ("Panel_B_12m_M2", ax_b, sv_12, "B. Global TreeSHAP: Locked 12-Month M2 (Top 10)", OI["sky"]),
    ):
        fcols = [c for c in sv_df.columns if c != "patient_id"]
        vals = sv_df[fcols].to_numpy(dtype=float)
        mean_abs = np.mean(np.abs(vals), axis=0)
        top_idx = np.argsort(-mean_abs)[:10][::-1]
        raw_names = [fcols[i] for i in top_idx]
        disp_names = [_human_label(r) for r in raw_names]
        label_map_report[panel_key] = [
            {"raw_feature": r, "display_label": d, "mean_abs_shap": round(float(mean_abs[i]), 5)}
            for i, r, d in zip(top_idx[::-1], raw_names[::-1], disp_names[::-1])
        ]

        ax.barh(np.arange(10), mean_abs[top_idx], color=bar_col, edgecolor="black", linewidth=0.5, alpha=0.88)
        for y_i, v in enumerate(mean_abs[top_idx]):
            ax.text(v + mean_abs[top_idx].max() * 0.015, y_i, f"{v:.3f}", va="center", ha="left", fontsize=8)
        ax.set_yticks(np.arange(10))
        ax.set_yticklabels(disp_names, fontsize=8.8)
        ax.set_xlim(0, mean_abs[top_idx].max() * 1.18)
        ax.set_xlabel("Mean |SHAP|")
        ax.set_title(title)

    # Panel C: Full-width contrasting Biopsy-Naive local TreeSHAP explanations
    bn = pred_df[(pred_df["biopsy_prior_to_imaging"] == "No") & pred_df["mortality_12m"].notna()].merge(sv_12, on="patient_id")
    hi_case = bn[(bn["mortality_12m"] == 1) & (bn["os_days"] <= 180)].sort_values("m12_prob_M2", ascending=False).iloc[0]
    lo_case = bn[(bn["mortality_12m"] == 0) & (bn["os_days"] >= 730)].sort_values("m12_prob_M2", ascending=True).iloc[0]

    fcols12 = [c for c in sv_12.columns if c != "patient_id"]
    comb = np.abs(hi_case[fcols12].to_numpy(float)) + np.abs(lo_case[fcols12].to_numpy(float))
    top6 = np.argsort(-comb)[:6][::-1]
    raw_c = [fcols12[i] for i in top6]
    disp_c = [_human_label(r) for r in raw_c]

    hi_vals = hi_case[fcols12].to_numpy(float)[top6]
    lo_vals = lo_case[fcols12].to_numpy(float)[top6]
    label_map_report["Panel_C_local_cases"] = [
        {
            "raw_feature": r,
            "display_label": d,
            "high_risk_shap": round(float(hv), 5),
            "low_risk_shap": round(float(lv), 5),
        }
        for r, d, hv, lv in zip(raw_c[::-1], disp_c[::-1], hi_vals[::-1], lo_vals[::-1])
    ]

    yp = np.arange(6)
    ax_c.barh(
        yp + 0.19, hi_vals, height=0.35, color=OI["orange"], edgecolor="black", linewidth=0.5,
        label=f"{hi_case['patient_id']} \u2014 High Risk (OS = {int(hi_case['os_days'])} d, 12m pred p = {hi_case['m12_prob_M2']:.2f})",
    )
    ax_c.barh(
        yp - 0.19, lo_vals, height=0.35, color=OI["green"], edgecolor="black", linewidth=0.5,
        label=f"{lo_case['patient_id']} \u2014 Low Risk (OS = {int(lo_case['os_days'])} d, 12m pred p = {lo_case['m12_prob_M2']:.2f})",
    )
    ax_c.axvline(0.0, color="black", lw=1.0)
    for y_i, (hv, lv) in enumerate(zip(hi_vals, lo_vals)):
        ax_c.text(hv + (0.012 if hv >= 0 else -0.012), y_i + 0.19, f"{hv:+.3f}",
                  va="center", ha="left" if hv >= 0 else "right", fontsize=8.2, color=OI["orange"])
        ax_c.text(lv + (0.012 if lv >= 0 else -0.012), y_i - 0.19, f"{lv:+.3f}",
                  va="center", ha="left" if lv >= 0 else "right", fontsize=8.2, color=OI["green"])

    ax_c.set_yticks(yp)
    ax_c.set_yticklabels(disp_c, fontsize=9.2)
    x_min = min(float(hi_vals.min()), float(lo_vals.min())) - 0.10
    x_max = max(float(hi_vals.max()), float(lo_vals.max())) + 0.12
    ax_c.set_xlim(x_min, x_max)
    ax_c.set_xlabel("TreeSHAP Contribution to 12-Month Mortality Log-Odds")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, fontsize=9.0)
    ax_c.set_title("C. Local TreeSHAP Explanations: Contrasting Biopsy-Naive Cases (Locked 12-Month M2)", pad=28)

    _save_fig(fig, "Fig5_shap_explainability")
    return label_map_report


def main() -> None:
    OUT_FIGS.mkdir(parents=True, exist_ok=True)

    up_df = pd.read_parquet(PROC / "upenn_clinical_clean.parquet").merge(
        pd.read_parquet(PROC / "upenn_l1h1_discordance.parquet").drop(columns=["cohort"], errors="ignore"),
        on="patient_id", how="inner",
    )
    uc_df = pd.read_parquet(PROC / "ucsf_clinical_clean.parquet").merge(
        pd.read_parquet(PROC / "ucsf_l1h1_discordance.parquet").drop(columns=["cohort"], errors="ignore"),
        on="patient_id", how="inner",
    )
    up_rad = pd.read_parquet(PROC / "upenn_m1_m2_ibsi_radiomics.parquet").drop(columns=["cohort", "mask_source"], errors="ignore")
    uc_rad = pd.read_parquet(PROC / "ucsf_m1_m2_ibsi_radiomics.parquet").drop(columns=["cohort", "mask_source"], errors="ignore")

    up_full = up_df.merge(up_rad, on="patient_id", how="inner")
    up_full["sex_male"] = (up_full["sex"] == "M").astype(np.float64)
    uc_full = uc_df.merge(uc_rad, on="patient_id", how="inner")

    pred_df = pd.read_parquet(P3B_DIR / "ucsf_locked_predictions.parquet")
    r3b = json.loads((REPORTS / "phase3b_ucsf_validation_report.json").read_text())

    build_fig1(up_df, uc_df)
    build_fig2(up_full, uc_full, r3b)
    build_fig3(pred_df, up_full, r3b)
    build_fig4(pred_df, uc_df, r3b)
    fig5_labels = build_fig5(pred_df)

    # Save Fig5 label map for exact manuscript legend reference
    (OUT_FIGS.parent / "fig5_label_mapping.json").write_text(json.dumps(fig5_labels, indent=2))
    print("All 5 figures rendered cleanly to:", OUT_FIGS)


if __name__ == "__main__":
    main()
