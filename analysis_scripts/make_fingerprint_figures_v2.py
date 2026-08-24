#!/usr/bin/env python
"""Regenerate fingerprint figures with a revised UMAP presentation (v2).

Preserves the legacy analysis pipeline from ``make_fingerprint_figures.py``:
  fingerprints_vif_drop.pkl -> symlog(|skew|>2) -> RobustScaler
  -> UMAP(n_neighbors=30, min_dist=0.1, init='pca', random_state=42)
  -> neighborhood purity at k=30 on the embedding
  -> z-scored intra/inter-class distances in scaled feature space

Only the UMAP figure styling/export differs. The distance-z figure is still
produced for completeness but written with a ``_v2`` suffix so the original
outputs are never overwritten.

Outputs:
  ../figures/fingerprints_umap_v2.pdf
  ../figures/fingerprints_umap_v2.png
  ../figures/intra-inter_class_standard_scalar_dist_plot_v2.png
  fingerprint_numbers_v2.json
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

DATA = Path(__file__).resolve().parent.parent / "data" / "fingerprints_vif_drop.pkl"
FIGDIR = Path(__file__).resolve().parent.parent / "figures"
OUTJSON = Path(__file__).resolve().parent / "fingerprint_numbers_v2.json"

# Same class definitions / order as the original script. Unknown is listed
# first so it is drawn as the background layer in the UMAP figure.
CLASS_ORDER = ["Unknown", "ETG", "ITG_TEM", "KBM", "MTM"]

# FUSE / TurbulentTransport.jl MODE_COLORS:
#   ITG => :green, TEM => :orange, KBM => :violet, ETG => :blue, MTM => :red
# Combined ITG_TEM uses the ITG color. Unknown is not a FUSE mode (kept gray).
CLASS_COLORS = {
    "ETG": "#0000FF",
    "ITG_TEM": "#008000",
    "KBM": "#EE82EE",
    "MTM": "#FF0000",
    "Unknown": "#9A9A9A",
}

# Distance-z figure keeps the original light-mode styling.
DIST_CLASS_ORDER = ["ETG", "ITG_TEM", "KBM", "MTM", "Unknown"]
DIST_CLASS_COLORS = {
    "ETG": "#2a78d6",
    "ITG_TEM": "#eda100",
    "KBM": "#1baf7a",
    "MTM": "#e34948",
    "Unknown": "#898781",
}
INK = "#0b0b0b"
SEC = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"

# Rasterize scatter collections in PDF when N exceeds this (keeps text/axes
# vector while avoiding multi-MB path-heavy PDFs).
RASTERIZE_SCATTER_IF_N_GE = 2000


def apply_symlog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def load_and_scale():
    df = pd.read_pickle(DATA)
    df["mode_ID"] = df["mode_ID"].fillna("Unknown")
    df = df.dropna(subset=["gamma"]).copy()
    labels = df["mode_ID"].to_numpy()
    features = df.drop(columns=["directory", "suffix", "mode_ID"]).copy()

    skewed = features.apply(lambda c: c.skew()).pipe(lambda s: s[s.abs() > 2]).index
    for col in skewed:
        features[col] = features[col].apply(apply_symlog)
    x = RobustScaler().fit_transform(features)
    return x, labels, list(features.columns), list(skewed)


def neighborhood_purity(embedding, labels, k=30):
    """Per-class mean purity, exactly as legacy compute_neighborhood_metrics."""
    nn = NearestNeighbors(n_neighbors=k).fit(embedding)
    _, indices = nn.kneighbors(embedding)
    purity = np.empty(len(labels))
    for i, nbrs in enumerate(indices):
        counts = Counter(labels[nbrs])
        purity[i] = counts.most_common(1)[0][1] / k
    return {m: float(purity[labels == m].mean()) for m in np.unique(labels)}


def class_distance_zscores(x, labels):
    """Mean Euclidean distance for every (source, target) class pair, z-scored
    against the global pair-distance distribution."""
    d = pdist(x)
    mu, sd = d.mean(), d.std()
    dm = squareform(d)
    z = {}
    for a in DIST_CLASS_ORDER:
        ia = np.where(labels == a)[0]
        for b in DIST_CLASS_ORDER:
            ib = np.where(labels == b)[0]
            block = dm[np.ix_(ia, ib)]
            if a == b:
                vals = block[np.triu_indices(len(ia), k=1)]
            else:
                vals = block.ravel()
            z[(a, b)] = float((vals.mean() - mu) / sd)
    return z, float(mu), float(sd)


def style_axis_distance(ax):
    """Original distance-plot axis styling (unchanged presentation)."""
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=9, width=0.8)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(SEC)


def style_axis_umap(ax):
    """Clean UMAP axes: faint/no grid, no numeric tick labels."""
    ax.set_axisbelow(True)
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(
        axis="both",
        which="both",
        bottom=False,
        left=False,
        labelbottom=False,
        labelleft=False,
    )


def plot_umap(embedding, labels):
    """Revised UMAP figure: Unknown as background, CB-safe palette, exterior legend."""
    n = len(labels)
    rasterize = n >= RASTERIZE_SCATTER_IF_N_GE

    # Tight frame around every sample. Pad by a small fraction of the span so
    # scatter glyphs at the extrema stay inside the spines (limits sit on
    # point centers; unpadded min/max clips the marker discs).
    x0, x1 = float(embedding[:, 0].min()), float(embedding[:, 0].max())
    y0, y1 = float(embedding[:, 1].min()), float(embedding[:, 1].max())
    pad = 0.02
    dx, dy = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    xlim = (x0 - pad * dx, x1 + pad * dx)
    ylim = (y0 - pad * dy, y1 + pad * dy)
    data_aspect = (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])
    # Size the figure so the axes box matches the data aspect (no letterboxing
    # inside the frame). Leave a sliver for axis labels; bbox_inches='tight'
    # crops unused figure chrome on save.
    left, right, bottom, top = 0.07, 0.995, 0.08, 0.995
    fig_h = 5.4
    fig_w = fig_h * data_aspect * (top - bottom) / (right - left)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    style_axis_umap(ax)

    # Draw Unknown first (background), then identified classes on top.
    # Legend lists identified classes first, Unknown last.
    legend_order = ["ETG", "ITG_TEM", "KBM", "MTM", "Unknown"]
    for mode in CLASS_ORDER:
        mask = labels == mode
        if mode == "Unknown":
            size, alpha = 6.0, 0.55
        else:
            size, alpha = 9.0, 0.72
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            c=CLASS_COLORS[mode],
            s=size,
            alpha=alpha,
            linewidths=0,
            rasterized=rasterize,
            zorder=1 if mode == "Unknown" else 2,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_autoscale_on(False)

    ax.set_xlabel("UMAP 1", fontsize=11, color=INK, labelpad=2)
    ax.set_ylabel("UMAP 2", fontsize=11, color=INK, labelpad=2)

    # Identical marker size for every legend entry (independent of plot sizes).
    handles = [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker="o",
            markersize=8.0,
            markerfacecolor=CLASS_COLORS[m],
            markeredgecolor=CLASS_COLORS[m],
            markeredgewidth=0.0,
            label=f"{m.replace('_', '/')} ({int((labels == m).sum())})",
        )
        for m in legend_order
    ]

    # Place the legend in the open upper-right of the cloud so figure area
    # is used for information instead of an empty exterior strip.
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    leg = ax.legend(
        handles=handles,
        fontsize=9,
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
        title="Mode class",
        handletextpad=0.45,
        labelspacing=0.35,
        borderpad=0.4,
        markerscale=1.0,
    )
    leg.get_title().set_fontsize(9)
    leg.get_title().set_color(SEC)
    for t in leg.get_texts():
        t.set_color(SEC)
    leg.set_zorder(5)

    FIGDIR.mkdir(parents=True, exist_ok=True)

    pdf_out = FIGDIR / "fingerprints_umap_v2.pdf"
    png_out = FIGDIR / "fingerprints_umap_v2.png"
    fig.savefig(
        pdf_out,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.02,
        dpi=300,
    )
    fig.savefig(
        png_out,
        format="png",
        bbox_inches="tight",
        pad_inches=0.02,
        dpi=300,
    )
    plt.close(fig)
    return pdf_out, png_out, rasterize


def plot_distance_z(z):
    """Original distance-z figure content, written to a ``_v2`` path only."""
    fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=200)
    style_axis_distance(ax)
    xpos = np.arange(len(DIST_CLASS_ORDER))
    ax.axhline(0.0, color=BASE, linewidth=1.0, zorder=1)
    for src in DIST_CLASS_ORDER:
        vals = [z[(src, tgt)] for tgt in DIST_CLASS_ORDER]
        color = DIST_CLASS_COLORS[src]
        ax.plot(
            xpos,
            vals,
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=5,
            label=src.replace("_", "/"),
            zorder=3,
        )
        i = DIST_CLASS_ORDER.index(src)
        ax.plot(
            [xpos[i]],
            [vals[i]],
            marker="*",
            markersize=15,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=4,
        )
    ax.set_xticks(xpos)
    ax.set_xticklabels([c.replace("_", "/") for c in DIST_CLASS_ORDER], fontsize=10)
    ax.set_xlabel("Target class", fontsize=10, color=INK)
    ax.set_ylabel(r"$z$-scored mean pair distance", fontsize=10, color=INK)
    leg = ax.legend(
        fontsize=9, frameon=False, ncols=2, loc="upper left", title="Source class"
    )
    leg.get_title().set_fontsize(9)
    leg.get_title().set_color(SEC)
    for t in leg.get_texts():
        t.set_color(SEC)
    fig.tight_layout()
    out = FIGDIR / "intra-inter_class_standard_scalar_dist_plot_v2.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    import umap

    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    x, labels, feat_names, skewed = load_and_scale()
    counts = {m: int((labels == m).sum()) for m in np.unique(labels)}
    print(f"N = {len(labels)}, d = {x.shape[1]} features ({len(skewed)} symlogged)")
    print("class counts:", counts)

    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        metric="euclidean",
        init="pca",
        random_state=42,
    )
    embedding = reducer.fit_transform(x)
    purity = neighborhood_purity(embedding, labels, k=30)
    print("purity (k=30):", {k: round(v, 3) for k, v in sorted(purity.items())})

    z, mu, sd = class_distance_zscores(x, labels)
    print(f"global pair distance mean {mu:.3f}, std {sd:.3f}")
    for a in DIST_CLASS_ORDER:
        print(f"  {a:9s}", {b: round(z[(a, b)], 2) for b in DIST_CLASS_ORDER})

    pdf_out, png_out, rasterized = plot_umap(embedding, labels)
    dist_out = plot_distance_z(z)
    print("wrote", pdf_out)
    print("wrote", png_out)
    print("wrote", dist_out)
    print(
        "UMAP PDF scatter rasterized:"
        f" {rasterized} (threshold N>={RASTERIZE_SCATTER_IF_N_GE})"
    )

    OUTJSON.write_text(
        json.dumps(
            {
                "n_samples": len(labels),
                "n_features": x.shape[1],
                "n_symlogged": len(skewed),
                "feature_names": feat_names,
                "class_counts": counts,
                "purity_k30_nn30_md0.1": purity,
                "distance_zscores": {
                    f"{a}->{b}": z[(a, b)]
                    for a in DIST_CLASS_ORDER
                    for b in DIST_CLASS_ORDER
                },
                "global_pair_distance": {"mean": mu, "std": sd},
                "umap_outputs": {
                    "pdf": str(pdf_out),
                    "png": str(png_out),
                    "scatter_rasterized": rasterized,
                },
            },
            indent=2,
        )
        + "\n"
    )
    print("wrote", OUTJSON)


if __name__ == "__main__":
    main()
