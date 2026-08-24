#!/usr/bin/env python
"""Regenerate the Section-8 parameter-space coverage figure (v2).

Preserves the analysis of ``make_coverage_figure.py``:
  curated CSV -> MinMax normalization -> Halton reference
  -> global coverage (5,000 uniform probes -> nearest sample)
  -> local clustering (mean distance to 5 nearest neighbors)
  -> PCA variance profile -> priority ranking

Figure 6 presentation updates (this version only):
  * Distinct blue/green for MGKDB / Halton; black median markers
  * Panel (b): ``\\bar{d}_5 < 10^{-6}`` binned into the zero bar; log-hist
    cropped to start at ``10^{-5}``
  * Lowercase panel labels (a)/(b); Times New Roman throughout
  * Outputs written with a ``_v2`` suffix (originals untouched)

Data: ../data/MGKDB_unified_parameters_20260426_154819.csv

Outputs:
  ../figures/mgkdb_global_local_coverage_v2.pdf
  ../figures/mgkdb_global_local_coverage_v2.png
  coverage_numbers_v2.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import blended_transform_factory
from scipy.stats import qmc
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

CSV = Path(__file__).resolve().parent.parent / "data" / "MGKDB_unified_parameters_20260426_154819.csv"
FIGDIR = Path(__file__).resolve().parent.parent / "figures"
OUTJSON = Path(__file__).resolve().parent / "coverage_numbers_v2.json"

M_PROBES = 5000
SEED = 0
# Local-spacing display floor: values below this are counted in the
# panel-(b) "zero" bar rather than the log histogram.
D5_FLOOR = 1e-6
# Log-histogram x-axis lower limit (crop); may be above D5_FLOOR.
XMIN_HIST = 1e-5

# Distinct blue / green with high chroma contrast
MGKDB = "#0055A5"   # deep blue
HALTON = "#7CB518"  # bright lime green
MEDIAN = "#000000"  # shared median markers
INK = "#0b0b0b"
SEC = "#52514e"
MUTED = "#898781"
GRID = "#e8e7e1"
BASE = "#c3c2b7"


def configure_times_fonts() -> list[str]:
    """Prefer Times New Roman; collect fallback warnings if unavailable."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred = "Times New Roman"
    fallbacks: list[str] = []
    if preferred not in available:
        for alt in ("Times", "Nimbus Roman", "DejaVu Serif"):
            if alt in available:
                preferred = alt
                fallbacks.append(
                    f"Times New Roman not found; falling back to {alt!r}"
                )
                break
        else:
            preferred = "serif"
            fallbacks.append(
                "Times New Roman not found; using generic matplotlib serif family"
            )

    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": [preferred, "Times", "DejaVu Serif"],
            "font.style": "normal",
            "mathtext.fontset": "stix",  # Times-compatible math
            "axes.formatter.use_mathtext": True,
        }
    )
    return fallbacks


def style_axis(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, linewidth=0.55, alpha=0.9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=9, width=0.8)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(SEC)


def nearest_to_set(probes, samples):
    nn = NearestNeighbors(n_neighbors=1).fit(samples)
    d, _ = nn.kneighbors(probes)
    return d[:, 0]


def mean_knn(samples, k=5):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(samples)
    d, _ = nn.kneighbors(samples)
    return d[:, 1:].mean(axis=1)


def _data_x_to_axes_frac(ax, x: float) -> float:
    """Map a data x-coordinate to axes fraction (handles log x; no canvas draw)."""
    x0, x1 = ax.get_xlim()
    if ax.get_xscale() == "log":
        return float((np.log10(x) - np.log10(x0)) / (np.log10(x1) - np.log10(x0)))
    return float((x - x0) / (x1 - x0))


def _annotate_median(
    ax,
    x,
    label,
    *,
    side: str = "right",
    line_top: float = 0.88,
    style: str = "above",
) -> None:
    """Median dash with label above the tip, or vertical beside the line.

    style:
      'above'    — horizontal label centered on x, just above line_top
      'vertical' — rotated text beside the dash (side = 'left'|'right')
    """
    ax.axvline(
        x,
        ymin=0.0,
        ymax=line_top,
        color=MEDIAN,
        linestyle=(0, (4, 3)),
        linewidth=1.25,
        zorder=3,
        solid_capstyle="butt",
    )

    trans = blended_transform_factory(ax.transData, ax.transAxes)
    bbox = {
        "facecolor": "white",
        "edgecolor": "none",
        "boxstyle": "round,pad=0.18",
        "alpha": 1.0,
    }

    if style == "vertical":
        # Mid-height, offset slightly in axes x so glyphs clear the dash.
        x_ax = _data_x_to_axes_frac(ax, x)
        dx = 0.018 if side == "right" else -0.018
        ax.text(
            x_ax + dx,
            0.55,
            label,
            transform=ax.transAxes,
            color=MEDIAN,
            fontsize=7.5,
            rotation=90,
            ha="center",
            va="center",
            clip_on=False,
            zorder=6,
            bbox=bbox,
        )
    else:
        # Directly above the dashed-line tip (same data-x as the median).
        ax.text(
            x,
            line_top + 0.015,
            label,
            transform=trans,
            color=MEDIAN,
            fontsize=8.0,
            ha="center",
            va="bottom",
            clip_on=False,
            zorder=6,
            bbox=bbox,
        )


def main():
    font_warnings = configure_times_fonts()

    df = pd.read_csv(CSV)
    num = df.select_dtypes(include=[np.number])
    cols = list(num.columns)
    x_raw = num.to_numpy(dtype=float)
    n, d = x_raw.shape

    x = MinMaxScaler().fit_transform(x_raw)

    rng = np.random.default_rng(SEED)
    halton = qmc.Halton(d=d, seed=SEED).random(n)
    probes = rng.random((M_PROBES, d))

    g_data = nearest_to_set(probes, x)
    g_halton = nearest_to_set(probes, halton)
    l_data = mean_knn(x)
    l_halton = mean_knn(halton)

    # Zero / near-zero local spacing: anything below D5_FLOOR is shown in
    # the left bar of panel (b). The log-hist uses values >= XMIN_HIST.
    n_exact_zero_data = int(np.sum(l_data == 0.0))
    n_exact_zero_halton = int(np.sum(l_halton == 0.0))
    n_zero_data = int(np.sum(l_data < D5_FLOOR))
    n_zero_halton = int(np.sum(l_halton < D5_FLOOR))
    pct_zero_data = 100.0 * n_zero_data / n
    pct_zero_halton = 100.0 * n_zero_halton / n
    l_data_pos = l_data[l_data >= XMIN_HIST]
    l_halton_pos = l_halton[l_halton >= XMIN_HIST]

    stats = {
        "global_data": {
            "mean": float(g_data.mean()),
            "median": float(np.median(g_data)),
        },
        "global_halton": {
            "mean": float(g_halton.mean()),
            "median": float(np.median(g_halton)),
        },
        "global_ratio_mean": float(g_data.mean() / g_halton.mean()),
        "local_data": {
            "mean": float(l_data.mean()),
            "median": float(np.median(l_data)),
            "median_above_floor": float(np.median(l_data_pos)) if len(l_data_pos) else None,
            "n_zero_d5": n_zero_data,
            "pct_zero_d5": pct_zero_data,
            "n_exact_zero_d5": n_exact_zero_data,
            "d5_floor": D5_FLOOR,
        },
        "local_halton": {
            "mean": float(l_halton.mean()),
            "median": float(np.median(l_halton)),
            "median_above_floor": float(np.median(l_halton_pos))
            if len(l_halton_pos)
            else None,
            "n_zero_d5": n_zero_halton,
            "pct_zero_d5": pct_zero_halton,
            "n_exact_zero_d5": n_exact_zero_halton,
            "d5_floor": D5_FLOOR,
        },
    }

    pca = PCA().fit(x)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    participation = float((evr.sum() ** 2) / (evr ** 2).sum())

    n_top, n_bins = 8, 20
    loadings = pca.components_[:n_top]
    contribution = (loadings ** 2 * evr[:n_top, None]).sum(axis=0)
    contribution = contribution / contribution.sum()
    undercoverage = np.empty(d)
    for j in range(d):
        counts, _ = np.histogram(x[:, j], bins=n_bins, range=(0, 1))
        p = counts / counts.sum()
        p = p[p > 0]
        undercoverage[j] = 1.0 - (-(p * np.log(p)).sum() / np.log(n_bins))
    priority = contribution * undercoverage
    priority = priority / priority.sum()
    ranking = sorted(
        [
            {
                "param": cols[j],
                "priority": float(priority[j]),
                "contribution": float(contribution[j]),
                "undercoverage": float(undercoverage[j]),
            }
            for j in range(d)
        ],
        key=lambda r: -r["priority"],
    )

    ky_idx = cols.index("ky")
    non_ky = np.delete(x_raw, ky_idx, axis=1)
    uniq_physics = np.unique(non_ky, axis=0).shape[0]
    uniq_full = np.unique(x_raw, axis=0).shape[0]
    dupes = {
        "unique_physics_points_excl_ky": int(uniq_physics),
        "exact_duplicate_rows_incl_ky": int(n - uniq_full),
        "mean_rows_per_physics_point": float(n / uniq_physics),
        "note": (
            "exact_duplicate_rows_incl_ky is not the same quantity as "
            "n_zero_d5 (local neighbor spacing); do not equate them."
        ),
    }

    # ---- Figure: (a) global | (b) zero bar + log-hist local ----
    fig = plt.figure(figsize=(9.4, 3.75))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.15], wspace=0.30)

    # Panel (a): global coverage
    ax_a = fig.add_subplot(gs[0, 0])
    style_axis(ax_a)
    bins = np.linspace(0, max(g_data.max(), g_halton.max()) * 1.05, 45)
    ax_a.hist(g_data, bins=bins, density=True, color=MGKDB, alpha=0.78, label="MGKDB")
    ax_a.hist(
        g_halton,
        bins=bins,
        density=True,
        color=HALTON,
        alpha=0.72,
        label="Halton reference",
    )
    med_g_data = float(np.median(g_data))
    med_g_halton = float(np.median(g_halton))
    # Headroom above the tall Halton peak for median labels sitting on line tips.
    ax_a.set_ylim(0.0, ax_a.get_ylim()[1] * 1.35)
    _annotate_median(ax_a, med_g_halton, f"{med_g_halton:.2f}", line_top=0.90)
    _annotate_median(ax_a, med_g_data, f"{med_g_data:.2f}", line_top=0.90)
    ax_a.set_xlabel(
        r"Probe $\rightarrow$ nearest-sample distance $r^\star$",
        fontsize=10,
        color=INK,
    )
    ax_a.set_ylabel("Density", fontsize=10, color=INK)
    ax_a.set_title("(a) Global coverage", fontsize=10.5, color=INK, loc="left", pad=6)
    # Upper-right above the blue peak; below the median-label row (y≈0.97).
    leg_a = ax_a.legend(
        fontsize=8.0,
        frameon=True,
        facecolor="white",
        framealpha=1.0,
        edgecolor="0.85",
        fancybox=False,
        loc="upper right",
        bbox_to_anchor=(1.15, 0.88),
        borderpad=0.3,
        labelspacing=0.25,
        handlelength=1.0,
        handletextpad=0.4,
    )
    leg_a.get_frame().set_linewidth(0.6)
    for t in leg_a.get_texts():
        t.set_color(SEC)

    # Panel (b): nested zero-bar + positive log-histogram
    gs_b = gs[0, 1].subgridspec(1, 2, width_ratios=[0.18, 0.82], wspace=0.06)
    ax_z = fig.add_subplot(gs_b[0, 0])
    ax_b = fig.add_subplot(gs_b[0, 1], sharey=ax_z)
    style_axis(ax_z)
    style_axis(ax_b)

    # Zero-distance bars (counts from the plotted arrays).
    # Avoid log(0) for empty Halton zero count: omit the bar when count is 0.
    ax_z.set_yscale("log")
    if n_zero_data > 0:
        ax_z.bar(
            0.5,
            float(n_zero_data),
            width=0.7,
            color=MGKDB,
            alpha=0.85,
            align="center",
        )
    if n_zero_halton > 0:
        # Offset beside MGKDB if both are present.
        ax_z.bar(
            0.5 if n_zero_data == 0 else 1.05,
            float(n_zero_halton),
            width=0.7,
            color=HALTON,
            alpha=0.85,
            align="center",
        )
    ax_z.set_xticks([0.5])
    ax_z.set_xticklabels([r"$\bar{d}_5=0$"], fontsize=9, color=INK)
    ax_z.set_xlim(-0.2, 1.2)
    ax_z.set_ylabel("Count", fontsize=10, color=INK)

    # Positive-distance log histogram: crop at XMIN_HIST.
    xmin_b = XMIN_HIST
    xmax_b = max(l_data_pos.max(), l_halton_pos.max()) * 1.5
    logbins = np.logspace(np.log10(xmin_b), np.log10(xmax_b), 40)
    ax_b.hist(
        l_data_pos,
        bins=logbins,
        color=MGKDB,
        alpha=0.78,
        label="MGKDB",
    )
    ax_b.hist(
        l_halton_pos,
        bins=logbins,
        color=HALTON,
        alpha=0.72,
        label="Halton reference",
    )
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(xmin_b, xmax_b)
    # Tight y-limits from actual bin heights (no empty log decades).
    c_data, _ = np.histogram(l_data_pos, bins=logbins)
    c_halton, _ = np.histogram(l_halton_pos, bins=logbins)
    y_top = float(
        max(
            c_data.max() if len(c_data) else 1,
            c_halton.max() if len(c_halton) else 1,
            n_zero_data,
            n_zero_halton,
            1,
        )
    )
    y_bot = float(ax_b.get_ylim()[0])
    ax_b.set_ylim(y_bot, y_top * 1.45)
    ax_z.set_ylim(ax_b.get_ylim())

    # Count label flush on top of the zero bar (omit Halton when count is 0).
    if n_zero_data > 0:
        ax_z.text(
            0.5,
            float(n_zero_data),
            f"{n_zero_data} ({pct_zero_data:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=MGKDB,
            clip_on=False,
        )
    if n_zero_halton > 0:
        ax_z.text(
            0.5 if n_zero_data == 0 else 1.05,
            float(n_zero_halton),
            f"{n_zero_halton} ({pct_zero_halton:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=HALTON,
            clip_on=False,
        )

    # Medians of the displayed (above-floor) populations.
    med_l_data = float(np.median(l_data_pos))
    med_l_halton = float(np.median(l_halton_pos))
    _annotate_median(ax_b, med_l_data, f"{med_l_data:.2e}", line_top=0.92)
    _annotate_median(ax_b, med_l_halton, f"{med_l_halton:.2e}", line_top=0.92)
    ax_b.set_xlabel(
        r"Mean distance to 5 nearest neighbors $\bar{d}_5$",
        fontsize=10,
        color=INK,
    )
    plt.setp(ax_b.get_yticklabels(), visible=False)
    ax_b.tick_params(axis="y", length=0)
    for spine in ("left",):
        ax_b.spines[spine].set_visible(False)

    # Quiet gap between the MGKDB peak and the Halton spike (after x-crop).
    leg_b = ax_b.legend(
        fontsize=8.0,
        frameon=True,
        facecolor="white",
        framealpha=1.0,
        edgecolor="0.85",
        fancybox=False,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.88),
        borderpad=0.3,
        labelspacing=0.25,
        handlelength=1.0,
        handletextpad=0.4,
    )
    leg_b.get_frame().set_linewidth(0.6)
    for t in leg_b.get_texts():
        t.set_color(SEC)

    # Panel title spans the nested axes.
    ax_z.set_title(
        "(b) Local neighbor spacing",
        fontsize=10.5,
        color=INK,
        loc="left",
        pad=6,
    )

    FIGDIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGDIR / "mgkdb_global_local_coverage_v2.pdf"
    png_out = FIGDIR / "mgkdb_global_local_coverage_v2.png"
    fig.savefig(pdf_out, format="pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_out, format="png", dpi=400, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    OUTJSON.write_text(
        json.dumps(
            {
                "n_samples": n,
                "n_dims": d,
                "columns": cols,
                "normalization": "MinMaxScaler (full min-max)",
                "coverage": stats,
                "zero_d5": {
                    "mgkdb_count": n_zero_data,
                    "mgkdb_percent": pct_zero_data,
                    "halton_count": n_zero_halton,
                    "halton_percent": pct_zero_halton,
                    "mgkdb_exact_zero": n_exact_zero_data,
                    "halton_exact_zero": n_exact_zero_halton,
                    "d5_floor": D5_FLOOR,
                    "xmin_hist": XMIN_HIST,
                    "definition": (
                        f"l < {D5_FLOOR:g} on mean_knn arrays "
                        "(near-zeros binned with exact zeros in panel b); "
                        f"log-hist cropped to x >= {XMIN_HIST:g}"
                    ),
                },
                "pca": {
                    "n90": n90,
                    "n95": n95,
                    "participation_ratio": participation,
                    "cumvar_8": [float(v) for v in cum[:8]],
                },
                "priority_ranking": ranking,
                "duplicates": dupes,
                "font_warnings": font_warnings,
                "outputs": {"pdf": str(pdf_out), "png": str(png_out)},
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"N={n}, d={d}; "
        f"zero bar (<{D5_FLOOR:g}): MGKDB {n_zero_data} ({pct_zero_data:.2f}%), "
        f"Halton {n_zero_halton} ({pct_zero_halton:.2f}%)"
    )
    print(f"wrote {pdf_out}")
    print(f"wrote {png_out}")
    print(f"wrote {OUTJSON}")
    if font_warnings:
        for w in font_warnings:
            print(f"font warning: {w}", file=sys.stderr)


if __name__ == "__main__":
    main()
