#!/usr/bin/env python
"""Regenerate fingerprint figures (v3): UMAP from v2 + class-distance heat map.

Preserves the legacy analysis pipeline from ``make_fingerprint_figures.py`` /
``make_fingerprint_figures_v2.py``:
  fingerprints_vif_drop.pkl -> symlog(|skew|>2) -> RobustScaler
  -> UMAP(n_neighbors=30, min_dist=0.1, init='pca', random_state=42)
  -> neighborhood purity at k=30 on the embedding
  -> z-scored intra/inter-class distances in scaled feature space

Figure 4 (UMAP) styling matches v2. Figure 5 is redesigned as an annotated
lower-triangular heat map of the same standardized distances.

Outputs (v2 files are never overwritten):
  ../figures/fingerprints_umap_v3.pdf
  ../figures/fingerprints_umap_v3.png
  ../figures/fingerprint_class_distances_v3.pdf
  ../figures/fingerprint_class_distances_v3.png
  fingerprint_numbers_v3.json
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
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

DATA = Path(__file__).resolve().parent.parent / "data" / "fingerprints_vif_drop.pkl"
FIGDIR = Path(__file__).resolve().parent.parent / "figures"
OUTJSON = Path(__file__).resolve().parent / "fingerprint_numbers_v3.json"

# UMAP draw order: Unknown first (background layer).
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

# Heat-map / distance matrix order (requested for Figure 5).
HEATMAP_ORDER = ["ETG", "ITG_TEM", "KBM", "Unknown", "MTM"]

INK = "#0b0b0b"
SEC = "#52514e"
MUTED = "#898781"
BASE = "#c3c2b7"
CELL_EDGE = "#2a2a2a"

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


def class_distance_zscores(x, labels, class_order):
    """Mean Euclidean distance for every (source, target) class pair, z-scored
    against the global pair-distance distribution.

    Intra-class means use the upper triangle of the block with offset k=1, so
    self-pairs (diagonal zeros) are excluded.
    """
    d = pdist(x)
    mu, sd = d.mean(), d.std()
    dm = squareform(d)
    z = {}
    self_pairs_excluded = True
    for a in class_order:
        ia = np.where(labels == a)[0]
        for b in class_order:
            ib = np.where(labels == b)[0]
            block = dm[np.ix_(ia, ib)]
            if a == b:
                # k=1 excludes the diagonal (self-pairs).
                vals = block[np.triu_indices(len(ia), k=1)]
                if np.any(np.diag(block) != 0):
                    # Sanity: squareform diagonal is always 0; flag if not.
                    self_pairs_excluded = False
            else:
                vals = block.ravel()
            z[(a, b)] = float((vals.mean() - mu) / sd)
    return z, float(mu), float(sd), self_pairs_excluded


def style_axis_umap(ax):
    """Clean UMAP axes: no grid, no numeric tick labels."""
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
    """Figure 4 UMAP (v2 styling), written to ``_v3`` paths only."""
    n = len(labels)
    rasterize = n >= RASTERIZE_SCATTER_IF_N_GE

    x0, x1 = float(embedding[:, 0].min()), float(embedding[:, 0].max())
    y0, y1 = float(embedding[:, 1].min()), float(embedding[:, 1].max())
    pad = 0.02
    dx, dy = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    xlim = (x0 - pad * dx, x1 + pad * dx)
    ylim = (y0 - pad * dy, y1 + pad * dy)
    data_aspect = (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])
    left, right, bottom, top = 0.07, 0.995, 0.08, 0.995
    fig_h = 5.4
    fig_w = fig_h * data_aspect * (top - bottom) / (right - left)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    style_axis_umap(ax)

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
    pdf_out = FIGDIR / "fingerprints_umap_v3.pdf"
    png_out = FIGDIR / "fingerprints_umap_v3.png"
    fig.savefig(pdf_out, format="pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
    fig.savefig(png_out, format="png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    return pdf_out, png_out, rasterize


def _annotation_color(rgba) -> str:
    """Choose black/white text for contrast against a cell fill."""
    r, g, b = rgba[:3]
    # Relative luminance (sRGB-ish).
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#FFFFFF" if lum < 0.55 else "#1A1A1A"


def plot_distance_heatmap(z):
    """Annotated lower-triangular heat map of standardized class distances.

    Cells are drawn as vector ``Rectangle`` patches (not ``imshow``) so the
    PDF remains fully vector with no raster heat-map layer.
    """
    n = len(HEATMAP_ORDER)
    display = [c.replace("_", "/") for c in HEATMAP_ORDER]

    mat = np.full((n, n), np.nan, dtype=float)
    for i, a in enumerate(HEATMAP_ORDER):
        for j, b in enumerate(HEATMAP_ORDER):
            if i >= j:  # diagonal + lower triangle
                mat[i, j] = z[(a, b)]

    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    visible = mat[~mask]
    vmax = float(np.max(np.abs(visible)))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap("PRGn")

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Vector cells only on the diagonal + lower triangle; upper stays blank.
    for i in range(n):
        for j in range(n):
            if mask[i, j]:
                continue
            val = mat[i, j]
            face = cmap(norm(val))
            ax.add_patch(
                Rectangle(
                    (j - 0.5, i - 0.5),
                    1.0,
                    1.0,
                    facecolor=face,
                    edgecolor=CELL_EDGE,
                    linewidth=0.9,
                    joinstyle="miter",
                    zorder=2,
                )
            )
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color=_annotation_color(face),
                zorder=4,
            )

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)  # row 0 at top, matching conventional heat maps
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(display, fontsize=9, color=INK, rotation=0, ha="center")
    ax.set_yticklabels(display, fontsize=9, color=INK, rotation=0, va="center")
    ax.tick_params(length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Vector color bar (thin rectangles) — avoids a raster Image XObject in the PDF.
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.12)
    n_grad = 256
    grad_vals = np.linspace(-vmax, vmax, n_grad)
    for k, gv in enumerate(grad_vals):
        cax.add_patch(
            Rectangle(
                (0.0, k),
                1.0,
                1.0,
                facecolor=cmap(norm(gv)),
                edgecolor="none",
                linewidth=0,
            )
        )
    cax.set_xlim(0, 1)
    cax.set_ylim(0, n_grad)
    cax.set_xticks([])
    tick_vals = np.array([-vmax, -vmax / 2, 0.0, vmax / 2, vmax])
    tick_pos = (tick_vals + vmax) / (2 * vmax) * n_grad
    cax.set_yticks(tick_pos)
    cax.set_yticklabels([f"{t:.2f}" for t in tick_vals], fontsize=8, color=MUTED)
    cax.yaxis.set_label_position("right")
    cax.yaxis.tick_right()
    cax.tick_params(length=3, width=0.6, colors=MUTED, pad=2)
    for spine in cax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_edgecolor(BASE)
    cax.set_ylabel(
        r"Standardized mean pair distance, $z$",
        fontsize=9,
        color=INK,
        labelpad=8,
    )

    fig.tight_layout(pad=0.4)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGDIR / "fingerprint_class_distances_v3.pdf"
    png_out = FIGDIR / "fingerprint_class_distances_v3.png"
    fig.savefig(
        pdf_out,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white",
    )
    fig.savefig(
        png_out,
        format="png",
        dpi=400,
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white",
    )
    plt.close(fig)
    return pdf_out, png_out, mat, vmax


def main():
    import umap

    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",  # Times-like math glyphs for $z$, etc.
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

    # Compute z-scores over the heat-map class order (same formula as before).
    z, mu, sd, self_pairs_excluded = class_distance_zscores(
        x, labels, HEATMAP_ORDER
    )
    print(f"global pair distance mean {mu:.3f}, std {sd:.3f}")
    print(f"intra-class self-pairs excluded: {self_pairs_excluded}")
    print("z-matrix (rows/cols = HEATMAP_ORDER):")
    for a in HEATMAP_ORDER:
        row = {b.replace("_", "/"): round(z[(a, b)], 2) for b in HEATMAP_ORDER}
        print(f"  {a.replace('_', '/'):9s}", row)

    umap_pdf, umap_png, rasterized = plot_umap(embedding, labels)
    heat_pdf, heat_png, mat, vmax = plot_distance_heatmap(z)
    print("wrote", umap_pdf)
    print("wrote", umap_png)
    print("wrote", heat_pdf)
    print("wrote", heat_png)
    print(f"heatmap |z|_max for symmetric norm: {vmax:.4f}")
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
                "heatmap_class_order": HEATMAP_ORDER,
                "distance_zscores": {
                    f"{a}->{b}": z[(a, b)]
                    for a in HEATMAP_ORDER
                    for b in HEATMAP_ORDER
                },
                "distance_z_matrix": mat.tolist(),
                "intra_class_self_pairs_excluded": self_pairs_excluded,
                "global_pair_distance": {"mean": mu, "std": sd},
                "umap_outputs": {
                    "pdf": str(umap_pdf),
                    "png": str(umap_png),
                    "scatter_rasterized": rasterized,
                },
                "heatmap_outputs": {
                    "pdf": str(heat_pdf),
                    "png": str(heat_png),
                    "symmetric_vmax": vmax,
                },
            },
            indent=2,
        )
        + "\n"
    )
    print("wrote", OUTJSON)


if __name__ == "__main__":
    main()
