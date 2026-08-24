#!/usr/bin/env python3
"""Create the consolidated MGKDB workflow and record-structure figure.

The output is a true vector PDF suitable for inclusion in the manuscript.
Run from any directory; by default the PDF is written beside this script's
parent directory under ``figures``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

# Avoid Matplotlib attempting to write its cache in a protected home directory.
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mgkdb-matplotlib-cache")
)

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)


# Restrained blue-green palette, coordinated with the existing Figure 1.
# Typography follows the manuscript's serif body text while retaining robust
# fallbacks for collaborators who do not have Times New Roman installed.
SERIF_FONTS = [
    "Times New Roman",
    "Times",
    "STIX Two Text",
    "STIXGeneral",
    "DejaVu Serif",
]

NAVY = "#285A7E"
BLUE = "#4C83B6"
PALE_BLUE = "#DFECF5"
TEAL = "#168B83"
PALE_TEAL = "#DDF1EE"
GREEN = "#5B9E45"
PALE_GREEN = "#E4F1DF"
DEEP_GREEN = "#367A48"
INK = "#25323A"
# Dark text tones retain the palette's hue while improving small-type contrast.
TEXT_TEAL = "#116A65"
TEXT_GREEN = "#2F6F3F"
MID_GREY = "#53636E"
LINE_GREY = "#A9B6BE"
PANEL_BG = "#F8FBFC"
WHITE = "#FFFFFF"

ACCENT_TEXT = {
    NAVY: NAVY,
    BLUE: NAVY,
    TEAL: TEXT_TEAL,
    GREEN: TEXT_GREEN,
    DEEP_GREEN: TEXT_GREEN,
}


def configure_matplotlib() -> None:
    """Set publication-oriented PDF and typography defaults."""

    mpl.rcParams.update(
        {
            # Match the manuscript's Times-style body typography. The ordered
            # fallback list keeps the figure reproducible on non-macOS systems.
            "font.family": "serif",
            "font.serif": SERIF_FONTS,
            "font.size": 8.0,
            "font.weight": "normal",
            "mathtext.fontset": "stix",
            "text.color": INK,
            "text.antialiased": True,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "pdf.fonttype": 42,  # Embed TrueType fonts rather than Type 3 glyphs.
            "pdf.use14corefonts": False,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.transparent": False,
        }
    )


def panel_frame(ax: Axes, label: str, title: str) -> None:
    """Initialize one clean schematic panel."""

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")

    frame = FancyBboxPatch(
        (0.006, 0.006),
        0.988,
        0.988,
        boxstyle="round,pad=0.006,rounding_size=0.024",
        facecolor=PANEL_BG,
        edgecolor="#D6E0E5",
        linewidth=0.8,
        zorder=0,
    )
    ax.add_patch(frame)
    ax.text(
        0.035,
        0.955,
        label,
        ha="left",
        va="top",
        fontsize=10.0,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0.105,
        0.955,
        title,
        ha="left",
        va="top",
        fontsize=9.6,
        fontweight="bold",
        color=NAVY,
    )


def rounded_box(
    ax: Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    subtitle: str = "",
    *,
    facecolor: str = WHITE,
    edgecolor: str = NAVY,
    title_color: str | None = None,
    subtitle_color: str = MID_GREY,
    linewidth: float = 1.1,
    rounding: float = 0.025,
    title_size: float = 8.0,
    subtitle_size: float = 6.6,
    zorder: int = 3,
) -> FancyBboxPatch:
    """Draw a rounded workflow node with title and optional subtitle."""

    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.010,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)

    if subtitle:
        ax.text(
            x + width / 2,
            y + height * 0.62,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color or ACCENT_TEXT.get(edgecolor, edgecolor),
            linespacing=1.05,
            zorder=zorder + 1,
        )
        ax.text(
            x + width / 2,
            y + height * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=subtitle_size,
            color=subtitle_color,
            linespacing=1.12,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            x + width / 2,
            y + height / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color or ACCENT_TEXT.get(edgecolor, edgecolor),
            linespacing=1.05,
            zorder=zorder + 1,
        )
    return patch


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = NAVY,
    linewidth: float = 1.2,
    head_length: float = 0.028,
    head_width: float = 0.022,
    zorder: int = 7,
) -> None:
    """Draw a shaft + explicit triangle head (reliable at small figure sizes)."""

    start_arr = np.asarray(start, dtype=float)
    end_arr = np.asarray(end, dtype=float)
    delta = end_arr - start_arr
    length = float(np.linalg.norm(delta))
    if length < 1e-9:
        return

    direction = delta / length
    # Keep a usable shaft even when the total span is short.
    head_length = min(head_length, 0.45 * length)
    shaft_end = end_arr - direction * head_length
    ax.plot(
        [start_arr[0], shaft_end[0]],
        [start_arr[1], shaft_end[1]],
        color=color,
        linewidth=linewidth,
        solid_capstyle="butt",
        zorder=zorder,
        clip_on=False,
    )

    normal = np.array([-direction[1], direction[0]], dtype=float)
    left = end_arr - direction * head_length + 0.5 * head_width * normal
    right = end_arr - direction * head_length - 0.5 * head_width * normal
    ax.add_patch(
        Polygon(
            [end_arr, left, right],
            closed=True,
            facecolor=color,
            edgecolor=color,
            linewidth=0.4,
            zorder=zorder + 0.1,
            clip_on=False,
        )
    )


def database_cylinder(
    ax: Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    *,
    facecolor: str = PALE_BLUE,
    edgecolor: str = NAVY,
    label: str = "MGKDB",
    sublabel: str = "MongoDB",
    zorder: int = 3,
) -> None:
    """Draw a compact database cylinder with uniform stroke widths."""

    x, y = xy
    cx = x + width / 2
    cap_h = height * 0.17
    y_bottom = y + cap_h / 2
    y_top = y + height - cap_h / 2
    a = width / 2
    b = cap_h / 2
    lw = 1.15
    stroke = dict(
        color=edgecolor,
        linewidth=lw,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder + 2,
        clip_on=True,
    )

    # Fills (no strokes).
    ax.add_patch(
        Ellipse(
            (cx, y_bottom),
            width,
            cap_h,
            facecolor=facecolor,
            edgecolor="none",
            zorder=zorder,
        )
    )
    ax.add_patch(
        Rectangle(
            (x, y_bottom),
            width,
            y_top - y_bottom,
            facecolor=facecolor,
            edgecolor="none",
            zorder=zorder,
        )
    )
    ax.add_patch(
        Ellipse(
            (cx, y_top),
            width,
            cap_h,
            facecolor=WHITE,
            edgecolor="none",
            zorder=zorder + 1,
        )
    )

    # Outline: every stroke is the same Line2D linewidth.
    theta = np.linspace(0.0, 2.0 * np.pi, 181)
    ax.plot(cx + a * np.cos(theta), y_top + b * np.sin(theta), **stroke)
    ax.plot([cx - a, cx - a], [y_bottom, y_top], **stroke)
    ax.plot([cx + a, cx + a], [y_bottom, y_top], **stroke)
    theta_b = np.linspace(np.pi, 2.0 * np.pi, 91)
    ax.plot(cx + a * np.cos(theta_b), y_bottom + b * np.sin(theta_b), **stroke)

    # Labels sit in the open body, clear of the top rim's lower curve.
    top_rim_bottom = y_top - b
    label_y = 0.5 * (top_rim_bottom + y_bottom) + 0.012
    ax.text(
        cx,
        label_y,
        label,
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=ACCENT_TEXT.get(edgecolor, edgecolor),
        zorder=zorder + 3,
    )
    ax.text(
        cx,
        label_y - 0.040,
        sublabel,
        ha="center",
        va="center",
        fontsize=5.9,
        color=MID_GREY,
        zorder=zorder + 3,
    )


def draw_ingestion_node(
    ax: Axes,
    center: tuple[float, float] = (0.485, 0.735),
    radius: float = 0.128,
) -> tuple[tuple[float, float], float]:
    """Draw the circular ingestion/standardization node in panel (a)."""

    # Single ring maximizes usable interior (avoids a second inner ring clipping text).
    ax.add_patch(
        Circle(
            center,
            radius=radius,
            facecolor=WHITE,
            edgecolor=GREEN,
            linewidth=2.8,
            zorder=3,
        )
    )
    ax.add_patch(
        Circle(
            center,
            radius=radius - 0.012,
            facecolor=PALE_GREEN,
            edgecolor="none",
            zorder=4,
        )
    )
    ax.add_patch(
        Circle(
            center,
            radius=radius - 0.020,
            facecolor=WHITE,
            edgecolor="none",
            zorder=4,
        )
    )
    # The three baselines are optically centered and separated for Times' ascenders.
    ax.text(
        center[0],
        center[1] + 0.024,
        "Ingest +",
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=TEXT_GREEN,
        zorder=5,
    )
    ax.text(
        center[0],
        center[1],
        "Standardize",
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=TEXT_GREEN,
        zorder=5,
    )
    ax.text(
        center[0],
        center[1] - 0.031,
        "Pyrokinetics",
        ha="center",
        va="center",
        fontsize=5.4,
        fontstyle="italic",
        color=MID_GREY,
        zorder=5,
    )
    return center, radius


def draw_workflow_panel(ax: Axes) -> None:
    """Panel (a): operational data flow through MGKDB."""

    panel_frame(ax, "(a)", "Operational Workflow")

    # Balanced top-row geometry: equal gaps (and arrow lengths) between the
    # three nodes, while preserving the circle/cylinder sizes that fit labels.
    y_flow = 0.735
    gap = 0.090
    sim_w, sim_h = 0.250, 0.145
    sim_xy = (0.038, y_flow - 0.5 * sim_h)
    circ_r = 0.128
    circ_center = (sim_xy[0] + sim_w + gap + circ_r, y_flow)
    cyl_w, cyl_h = 0.205, 0.225
    cyl_xy = (circ_center[0] + circ_r + gap, y_flow - 0.5 * cyl_h)

    rounded_box(
        ax,
        sim_xy,
        sim_w,
        sim_h,
        "Simulation\nRecords",
        "GENE | CGYRO | TGLF",
        facecolor=PALE_TEAL,
        edgecolor=TEAL,
        title_size=7.0,
        subtitle_size=5.9,
    )
    draw_ingestion_node(ax, center=circ_center, radius=circ_r)
    database_cylinder(
        ax,
        cyl_xy,
        cyl_w,
        cyl_h,
        facecolor=PALE_BLUE,
        edgecolor=NAVY,
    )

    # Equal-length arrows with a small pad off each node edge.
    pad = 0.006
    sim_right = sim_xy[0] + sim_w
    circ_left = circ_center[0] - circ_r
    circ_right = circ_center[0] + circ_r
    cyl_left = cyl_xy[0]
    arrow(ax, (sim_right + pad, y_flow), (circ_left - pad, y_flow), color=TEAL)
    arrow(ax, (circ_right + pad, y_flow), (cyl_left - pad, y_flow), color=GREEN)

    # Fan-out from MGKDB to three complementary user paths.
    cyl_cx = cyl_xy[0] + 0.5 * cyl_w
    cyl_bottom = cyl_xy[1]
    box_y, box_h = 0.265, 0.175
    box_top = box_y + box_h
    bus_y = 0.545
    # Stop arrowheads clearly above the boxes so heads stay visible.
    arrow_tip_y = box_top + 0.022
    # Derive the right branch from the database center so the stem, bus
    # endpoint, arrow shaft, and destination box share one exact x coordinate.
    drop_centers = (0.170, 0.500, cyl_cx)

    rounded_box(
        ax,
        (drop_centers[0] - 0.125, box_y),
        0.25,
        box_h,
        "Explore + Query",
        "Python | CLI | GUI",
        facecolor=PALE_BLUE,
        edgecolor=BLUE,
        title_size=7.0,
        subtitle_size=6.2,
    )
    rounded_box(
        ax,
        (drop_centers[1] - 0.145, box_y),
        0.29,
        box_h,
        "Download +\nReproduce",
        "Native Files | Provenance",
        facecolor=PALE_GREEN,
        edgecolor=GREEN,
        title_size=7.0,
        subtitle_size=5.9,
    )
    rounded_box(
        ax,
        (drop_centers[2] - 0.135, box_y),
        0.27,
        box_h,
        "Analyze + Model",
        "Compare | Validate\nVisualize | Surrogate",
        facecolor=PALE_TEAL,
        edgecolor=TEAL,
        title_size=7.0,
        subtitle_size=6.1,
    )

    ax.plot(
        [cyl_cx, cyl_cx],
        [cyl_bottom, bus_y],
        color=NAVY,
        linewidth=1.15,
        solid_capstyle="round",
        zorder=2,
    )
    ax.plot(
        [drop_centers[0], drop_centers[-1]],
        [bus_y, bus_y],
        color=NAVY,
        linewidth=1.15,
        solid_capstyle="round",
        zorder=2,
    )
    for cx in drop_centers:
        arrow(
            ax,
            (cx, bus_y),
            (cx, arrow_tip_y),
            color=NAVY,
            linewidth=1.2,
            head_length=0.034,
            head_width=0.028,
            zorder=7,
        )

    ax.text(
        0.5,
        0.105,
        "One queryable archive supports inspection,\nreproduction, and downstream science.",
        ha="center",
        va="center",
        fontsize=6.5,
        color=INK,
        linespacing=1.2,
    )


def collection_tabs(ax: Axes) -> None:
    """Draw the LinearRuns and NonlinRuns collection tabs."""

    rounded_box(
        ax,
        (0.23, 0.795),
        0.25,
        0.09,
        "LinearRuns",
        facecolor=PALE_BLUE,
        edgecolor=BLUE,
        title_size=7.2,
        rounding=0.018,
    )
    rounded_box(
        ax,
        (0.52, 0.795),
        0.25,
        0.09,
        "NonlinRuns",
        facecolor=PALE_GREEN,
        edgecolor=GREEN,
        title_size=7.2,
        rounding=0.018,
    )
    ax.text(
        0.50,
        0.755,
        "One run = one MongoDB document",
        ha="center",
        va="center",
        fontsize=6.4,
        color=MID_GREY,
    )
    arrow(
        ax,
        (0.50, 0.737),
        (0.50, 0.687),
        color=LINE_GREY,
        linewidth=0.9,
        head_length=0.018,
        head_width=0.016,
    )


def draw_document_stack(ax: Axes) -> None:
    """Draw the four principal branches of one MGKDB document."""

    x, y, width, layer_h = 0.31, 0.245, 0.38, 0.105
    labels = (
        ("Diagnostics", "#DCEFE8", TEXT_GREEN),
        ("Gyrokinetics IMAS", "#DDEBF5", NAVY),
        ("Files", "#E5F1DF", TEXT_GREEN),
        ("Metadata", "#D9ECEA", TEXT_TEAL),
    )

    # Soft shadow and document container.
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.009, y - 0.009),
            width,
            4 * layer_h,
            boxstyle="round,pad=0.004,rounding_size=0.024",
            facecolor="#DDE5E9",
            edgecolor="none",
            alpha=0.65,
            zorder=1,
        )
    )
    outer = FancyBboxPatch(
        (x, y),
        width,
        4 * layer_h,
        boxstyle="round,pad=0.004,rounding_size=0.024",
        facecolor=WHITE,
        edgecolor=NAVY,
        linewidth=1.15,
        zorder=2,
    )
    ax.add_patch(outer)

    for index, (label, fill, text_color) in enumerate(labels):
        yy = y + index * layer_h
        # A slight inset ensures the colored layers remain inside the rounded frame.
        ax.add_patch(
            Rectangle(
                (x + 0.004, yy + 0.003),
                width - 0.008,
                layer_h - 0.006,
                facecolor=fill,
                edgecolor="none",
                zorder=3,
            )
        )
        if index > 0:
            ax.plot(
                [x + 0.012, x + width - 0.012],
                [yy, yy],
                color=WHITE,
                linewidth=1.0,
                zorder=4,
            )
        ax.text(
            x + width / 2,
            yy + layer_h / 2,
            label,
            ha="center",
            va="center",
            fontsize=7.65 if label != "Gyrokinetics IMAS" else 7.25,
            fontweight="bold",
            color=text_color,
            zorder=5,
        )

    # Callouts sit clear of the document; connectors stop short of the labels.
    callouts = (
        (0.255, y + 3.5 * layer_h, "Provenance, tags,\nand quality", TEAL, "left"),
        (0.72, y + 2.5 * layer_h, "Native inputs\nand outputs", GREEN, "right"),
        (0.255, y + 1.5 * layer_h, "Common physics\nrepresentation", NAVY, "left"),
        (0.72, y + 0.5 * layer_h, "Derived quantities\nfor analysis", DEEP_GREEN, "right"),
    )
    for anchor, cy, label, color, side in callouts:
        if side == "left":
            ax.plot(
                [anchor, x - 0.01],
                [cy, cy],
                color=color,
                linewidth=0.85,
                zorder=2,
            )
            text_x, ha = anchor - 0.012, "right"
        else:
            ax.plot(
                [x + width + 0.01, anchor],
                [cy, cy],
                color=color,
                linewidth=0.85,
                zorder=2,
            )
            text_x, ha = anchor + 0.012, "left"
        ax.text(
            text_x,
            cy,
            label,
            ha=ha,
            va="center",
            fontsize=6.4,
            color=INK,
            linespacing=1.12,
            zorder=5,
        )

    ax.text(
        0.50,
        0.185,
        "Large binary files are stored through GridFS.",
        ha="center",
        va="center",
        fontsize=6.4,
        color=MID_GREY,
    )


def draw_record_panel(ax: Axes) -> None:
    """Panel (b): document and collection structure."""

    panel_frame(ax, "(b)", "MGKDB Record Structure")
    collection_tabs(ax)
    draw_document_stack(ax)
    ax.text(
        0.50,
        0.105,
        "Code-native and standardized representations\nremain linked in one document.",
        ha="center",
        va="center",
        fontsize=6.5,
        color=INK,
        linespacing=1.2,
    )


def build_figure() -> plt.Figure:
    """Assemble and return the two-panel publication figure."""

    configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.40, 3.72))
    fig.patch.set_facecolor(WHITE)
    fig.subplots_adjust(left=0.012, right=0.988, bottom=0.022, top=0.985, wspace=0.035)
    draw_workflow_panel(axes[0])
    draw_record_panel(axes[1])
    return fig


def parse_args() -> argparse.Namespace:
    default_output = (
        Path(__file__).resolve().parents[1]
        / "figures"
        / "mgkdb_consolidated_architecture.pdf"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"Output PDF path (default: {default_output})",
    )
    parser.add_argument(
        "--svg",
        type=Path,
        default=None,
        help="Optional SVG output path generated from the same vector artwork.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    fig = build_figure()
    fig.savefig(
        args.output,
        format="pdf",
        bbox_inches=None,
        facecolor=WHITE,
    )
    if args.svg is not None:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            args.svg,
            format="svg",
            bbox_inches=None,
            facecolor=WHITE,
        )
    plt.close(fig)
    print(args.output.resolve())


if __name__ == "__main__":
    main()