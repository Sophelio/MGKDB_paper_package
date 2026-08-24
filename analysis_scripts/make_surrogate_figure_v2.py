#!/usr/bin/env python
"""Regenerate the Section-8 surrogate parity figure (v2).

Preserves the training pipeline of ``make_surrogate_figure.py`` /
``mgkdb_surrogate.train_surrogate``:
  iter_portals.npz (50 runs x 38 features)
  -> Pipeline(StandardScaler, Ridge(alpha=max(1, n_outputs/2), random_state=0))
  -> KFold(5, shuffle=True, random_state=0)

Metric correction (v2):
  Primary multi-output score is sklearn ``r2_score(..., multioutput=
  "uniform_average")`` computed within each fold. Component-wise scores use
  ``multioutput="raw_values"``. The original pooled ratio
  ``1 - sum((y-p)^2) / sum((y-mean)^2)`` is retained only under a ``legacy``
  field for manuscript comparison.

Panel (a): flux_energy_total OOF scatter for [Q_e, summed Q_i], annotated with
  the foldwise uniform-average R^2 of those two outputs.
Panel (b): gamma_peak component 0 (gamma_max) from the same multi-output OOF
  predictions; annotated with the component-0 foldwise R^2 only.

gamma_peak component verification (see data_generation/surrogate/
mgkdb_surrogate/extract_dataset.py::reduce_labels):
  gamma_peak = [gamma_ky[peak_ky_idx], ky[peak_ky_idx], freq[...]]
  so index 0 is the peak growth rate gamma_max.

Outputs (versioned; originals untouched):
  ../figures/surrogate_parity_v2.pdf
  ../figures/surrogate_parity_v2.png
  surrogate_numbers_v2.json
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent.parent / "data" / "iter_portals.npz"
FIGDIR = Path(__file__).resolve().parent.parent / "figures"
OUTJSON = Path(__file__).resolve().parent / "surrogate_numbers_v2.json"

TARGETS = [
    "flux_energy_total",
    "flux_energy",
    "gamma_peak",
    "gamma_ky",
    "eigenvalue_raw",
    "intensity_raw",
    "ql_flux_raw",
    "sum_flux_raw",
]
MLP_TARGETS = ["flux_energy_total", "flux_energy", "gamma_peak", "gamma_ky"]

CV_FOLDS = 5
CV_SHUFFLE = True
CV_SEED = 0

# Colorblind-friendly palette (Okabe–Ito)
BLUE = "#0072B2"   # Q_e
GREEN = "#009E73"  # summed Q_i
INK = "#0b0b0b"
SEC = "#52514e"
MUTED = "#898781"
GRID = "#e8e7e1"
BASE = "#c3c2b7"

# Documented component layout for label_gamma_peak (see extract_dataset.py).
GAMMA_PEAK_COMPONENTS = {
    0: "gamma_max",
    1: "ky_at_peak",
    2: "omega_at_peak",
}
GAMMA_MAX_INDEX = 0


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
            "mathtext.fontset": "stix",
            "axes.formatter.use_mathtext": True,
        }
    )
    return fallbacks


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model(model_type: str, n_outputs: int) -> Pipeline:
    if model_type == "ridge":
        reg = Ridge(alpha=max(1.0, n_outputs / 2.0), random_state=0)
    else:
        reg = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=5000,
            random_state=0,
            early_stopping=True,
            validation_fraction=0.15,
        )
    return Pipeline([("scaler", StandardScaler()), ("regressor", reg)])


def _legacy_pooled_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Original pooled / variance-pooled ratio used in v1 (not uniform-average)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2)
    if ss_tot == 0.0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def cv_metrics_and_oof(
    x: np.ndarray,
    y: np.ndarray,
    model_type: str = "ridge",
    folds: int = CV_FOLDS,
) -> tuple[dict, np.ndarray, list[dict]]:
    """Out-of-fold predictions with corrected per-fold R^2 metrics.

    Scaling and fitting are performed independently inside each training fold
    via ``clone(Pipeline(StandardScaler, regressor))``.
    """
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    n_outputs = y.shape[1]
    model = build_model(model_type, n_outputs)
    oof = np.empty_like(y, dtype=float)

    fold_uniform: list[float] = []
    fold_legacy: list[float] = []
    fold_mae: list[float] = []
    fold_raw: list[np.ndarray] = []
    fold_details: list[dict] = []
    constant_output_folds: list[dict] = []

    kfold = KFold(n_splits=folds, shuffle=CV_SHUFFLE, random_state=CV_SEED)
    for fold_id, (train_idx, test_idx) in enumerate(kfold.split(x)):
        m = clone(model)
        m.fit(x[train_idx], y[train_idx])
        pred = np.asarray(m.predict(x[test_idx]), dtype=float).reshape(
            len(test_idx), -1
        )
        oof[test_idx] = pred
        y_test = y[test_idx]

        # Flag constant-output columns in this test fold (undefined single-output R^2).
        for j in range(n_outputs):
            if np.allclose(y_test[:, j], y_test[0, j]):
                constant_output_folds.append(
                    {
                        "fold": fold_id,
                        "output_index": j,
                        "note": "constant y in test fold; sklearn may return 0.0 or nan",
                    }
                )

        raw = r2_score(y_test, pred, multioutput="raw_values")
        raw = np.atleast_1d(np.asarray(raw, dtype=float))
        if n_outputs == 1:
            uniform = float(r2_score(y_test, pred))
        else:
            uniform = float(
                r2_score(y_test, pred, multioutput="uniform_average")
            )
        legacy = _legacy_pooled_r2(y_test, pred)
        mae = float(np.mean(np.abs(y_test - pred)))

        fold_uniform.append(uniform)
        fold_legacy.append(legacy)
        fold_mae.append(mae)
        fold_raw.append(raw)
        fold_details.append(
            {
                "fold": fold_id,
                "n_test": int(len(test_idx)),
                "r2_uniform_average": uniform,
                "r2_raw_values": [float(v) for v in raw],
                "r2_legacy_pooled": legacy,
                "mae": mae,
            }
        )

    raw_mat = np.vstack(fold_raw)  # (folds, n_outputs)
    metrics = {
        "cv_folds": folds,
        "n_outputs": int(n_outputs),
        # Primary corrected scores
        "r2_uniform_average_mean": float(np.mean(fold_uniform)),
        "r2_uniform_average_std": float(np.std(fold_uniform)),  # population std
        "r2_uniform_average_folds": [float(v) for v in fold_uniform],
        "r2_raw_values_mean": [float(v) for v in np.mean(raw_mat, axis=0)],
        "r2_raw_values_std": [float(v) for v in np.std(raw_mat, axis=0)],
        "r2_raw_values_folds": [[float(v) for v in row] for row in raw_mat],
        "mae_mean": float(np.mean(fold_mae)),
        "mae_std": float(np.std(fold_mae)),
        "legacy": {
            "description": (
                "Pooled ratio 1 - sum((y-p)^2)/sum((y-colmean)^2) as in "
                "make_surrogate_figure.py / train_surrogate.cross_val_metrics; "
                "not sklearn uniform_average."
            ),
            "r2_mean": float(np.mean(fold_legacy)),
            "r2_std": float(np.std(fold_legacy)),
            "r2_folds": [float(v) for v in fold_legacy],
        },
        "fold_details": fold_details,
        "constant_output_folds": constant_output_folds,
    }
    return metrics, oof, fold_details


def style_axis(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, linewidth=0.55, alpha=0.85)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=9, width=0.8)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(SEC)


def parity_panel(
    ax,
    series,
    r2_mean: float,
    r2_std: float,
    xlabel: str,
    ylabel: str,
    title: str,
    annotation: str,
    *,
    lo: float | None = None,
    legend_loc: str = "upper left",
    annot_xy: tuple[float, float] = (0.03, 0.03),
    annot_ha: str = "left",
    annot_va: str = "bottom",
) -> None:
    """series: list of (truth, pred, color, marker, label-or-None)."""
    allvals = np.concatenate([np.r_[t, p] for t, p, _, _, _ in series])
    lo_v = float(allvals.min()) if lo is None else float(lo)
    hi_v = float(allvals.max())
    pad = 0.05 * (hi_v - lo_v) if hi_v > lo_v else 0.05
    lims = (lo_v - pad if lo is None else lo_v, hi_v + pad)

    # Identity line spans the full plotted limits.
    ax.plot(
        lims,
        lims,
        color=MUTED,
        linestyle=(0, (4, 3)),
        linewidth=1.0,
        zorder=1,
        solid_capstyle="butt",
    )
    for truth, pred, color, marker, label in series:
        ax.scatter(
            truth,
            pred,
            s=28,
            c=color,
            marker=marker,
            alpha=0.85,
            linewidths=0,
            label=label,
            zorder=3,
            rasterized=False,
        )

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_box_aspect(1)
    ax.set_xlabel(xlabel, fontsize=10, color=INK)
    ax.set_ylabel(ylabel, fontsize=10, color=INK)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=6)

    ax.text(
        annot_xy[0],
        annot_xy[1],
        annotation,
        transform=ax.transAxes,
        ha=annot_ha,
        va=annot_va,
        fontsize=9.0,
        color=SEC,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "boxstyle": "round,pad=0.2",
            "alpha": 0.92,
        },
        zorder=5,
    )

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        leg = ax.legend(
            fontsize=9,
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            edgecolor="none",
            loc=legend_loc,
            borderpad=0.35,
        )
        for t in leg.get_texts():
            t.set_color(SEC)


def main() -> None:
    font_warnings = configure_times_fonts()

    data = np.load(DATA, allow_pickle=True)
    x = np.asarray(data["features"], dtype=float)
    feature_names = [str(n) for n in data["feature_names"]]
    print(f"N = {x.shape[0]}, d = {x.shape[1]} features")
    print(
        "gamma_peak components (from extract_dataset.reduce_labels): "
        + ", ".join(f"{i}={name}" for i, name in GAMMA_PEAK_COMPONENTS.items())
    )
    print(
        f"Verified: component {GAMMA_MAX_INDEX} is "
        f"{GAMMA_PEAK_COMPONENTS[GAMMA_MAX_INDEX]} (gamma_max)"
    )

    results: dict = {}
    oofs: dict = {}
    for target in TARGETS:
        y = np.asarray(data[f"label_{target}"], dtype=float)
        metrics, oof, _ = cv_metrics_and_oof(x, y, "ridge")
        results[target] = {"ridge": metrics}
        oofs[target] = (y if y.ndim > 1 else y.reshape(-1, 1), oof)
        print(
            f"  {target:18s} ridge  R2_uniform = "
            f"{metrics['r2_uniform_average_mean']:.3f} +/- "
            f"{metrics['r2_uniform_average_std']:.3f}  "
            f"(legacy pooled {metrics['legacy']['r2_mean']:.3f} +/- "
            f"{metrics['legacy']['r2_std']:.3f}; "
            f"{metrics['n_outputs']} outputs)"
        )
    for target in MLP_TARGETS:
        y = np.asarray(data[f"label_{target}"], dtype=float)
        metrics, _, _ = cv_metrics_and_oof(x, y, "mlp")
        results[target]["mlp"] = metrics
        print(
            f"  {target:18s} mlp    R2_uniform = "
            f"{metrics['r2_uniform_average_mean']:.3f} +/- "
            f"{metrics['r2_uniform_average_std']:.3f}"
        )

    # Panel-specific scores derived from the same multi-output OOF / fold metrics.
    flux_m = results["flux_energy_total"]["ridge"]
    panel_a_r2_mean = flux_m["r2_uniform_average_mean"]
    panel_a_r2_std = flux_m["r2_uniform_average_std"]

    gp_m = results["gamma_peak"]["ridge"]
    # Component-0 (gamma_max) foldwise R^2 from the multi-output model.
    gamma_max_folds = [row[GAMMA_MAX_INDEX] for row in gp_m["r2_raw_values_folds"]]
    panel_b_r2_mean = float(np.mean(gamma_max_folds))
    panel_b_r2_std = float(np.std(gamma_max_folds))
    gamma_peak_uniform_mean = gp_m["r2_uniform_average_mean"]
    gamma_peak_uniform_std = gp_m["r2_uniform_average_std"]

    print(
        f"Panel (a) flux_energy_total uniform-average R^2: "
        f"{panel_a_r2_mean:.3f} +/- {panel_a_r2_std:.3f}"
    )
    print(
        f"Panel (b) gamma_max-only (component {GAMMA_MAX_INDEX}) R^2: "
        f"{panel_b_r2_mean:.3f} +/- {panel_b_r2_std:.3f}"
    )
    print(
        f"gamma_peak full 3-component uniform-average R^2: "
        f"{gamma_peak_uniform_mean:.3f} +/- {gamma_peak_uniform_std:.3f}"
    )

    # ---- Figure ----
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6))

    y_flux, p_flux = oofs["flux_energy_total"]
    parity_panel(
        axes[0],
        [
            (y_flux[:, 0], p_flux[:, 0], BLUE, "o", r"$Q_e$"),
            (y_flux[:, 1], p_flux[:, 1], GREEN, "^", r"$Q_i$ (summed)"),
        ],
        panel_a_r2_mean,
        panel_a_r2_std,
        r"TGLF reference output",
        r"Ridge out-of-fold prediction",
        "(a) Total energy fluxes",
        rf"CV $R^2 = {panel_a_r2_mean:.2f} \pm {panel_a_r2_std:.2f}$"
        r" (uniform avg)",
        lo=0.0,
        legend_loc="upper left",
        annot_xy=(0.97, 0.03),
        annot_ha="right",
        annot_va="bottom",
    )
    style_axis(axes[0])

    y_gp, p_gp = oofs["gamma_peak"]
    parity_panel(
        axes[1],
        [
            (
                y_gp[:, GAMMA_MAX_INDEX],
                p_gp[:, GAMMA_MAX_INDEX],
                BLUE,
                "o",
                None,
            )
        ],
        panel_b_r2_mean,
        panel_b_r2_std,
        r"TGLF reference output",
        r"Ridge out-of-fold prediction",
        r"(b) Peak linear growth rate $\gamma_{\mathrm{max}}$",
        rf"CV $R^2 = {panel_b_r2_mean:.2f} \pm {panel_b_r2_std:.2f}$"
        r" ($\gamma_{\mathrm{max}}$ only)",
        lo=None,
        legend_loc="upper left",
        annot_xy=(0.03, 0.97),
        annot_ha="left",
        annot_va="top",
    )
    style_axis(axes[1])

    fig.tight_layout(w_pad=2.0)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIGDIR / "surrogate_parity_v2.pdf"
    png_out = FIGDIR / "surrogate_parity_v2.png"
    fig.savefig(pdf_out, format="pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_out, format="png", dpi=400, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", pdf_out)
    print("wrote", png_out)

    import matplotlib as mpl
    import sklearn

    ridge_params = {
        "alpha_rule": "max(1.0, n_outputs / 2.0)",
        "random_state": 0,
    }
    mlp_params = {
        "hidden_layer_sizes": [64, 32],
        "activation": "relu",
        "max_iter": 5000,
        "random_state": 0,
        "early_stopping": True,
        "validation_fraction": 0.15,
    }

    payload = {
        "n_samples": int(x.shape[0]),
        "n_features": int(x.shape[1]),
        "feature_names": feature_names,
        "dataset": {
            "path": str(DATA),
            "sha256": sha256_file(DATA),
        },
        "reproducibility": {
            "python": sys.version.replace("\n", " "),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": mpl.__version__,
        },
        "cross_validation": {
            "n_splits": CV_FOLDS,
            "shuffle": CV_SHUFFLE,
            "random_state": CV_SEED,
            "splitter": "sklearn.model_selection.KFold",
            "note": (
                "Scaler + model are fit independently inside each training fold "
                "(clone of Pipeline)."
            ),
        },
        "models": {
            "ridge": ridge_params,
            "mlp": mlp_params,
            "pipeline": ["StandardScaler", "regressor"],
        },
        "gamma_peak_components": {
            "definition_source": (
                "data_generation/surrogate/mgkdb_surrogate/extract_dataset.py"
                "::reduce_labels"
            ),
            "components": {
                str(i): name for i, name in GAMMA_PEAK_COMPONENTS.items()
            },
            "gamma_max_index": GAMMA_MAX_INDEX,
            "verified": True,
            "verification_note": (
                "gamma_peak[0] = gamma_ky[peak_ky_idx] = max_ky max_mode growth "
                "rate (gamma_max); [1] = ky at peak; [2] = frequency at peak mode."
            ),
        },
        "panel_scores": {
            "a_flux_energy_total_uniform_average": {
                "description": (
                    "Foldwise sklearn r2_score multioutput='uniform_average' "
                    "over [Q_e, summed Q_i]; mean +/- population std across folds."
                ),
                "r2_mean": panel_a_r2_mean,
                "r2_std": panel_a_r2_std,
                "r2_folds": flux_m["r2_uniform_average_folds"],
                "legacy_pooled_r2_mean": flux_m["legacy"]["r2_mean"],
                "legacy_pooled_r2_std": flux_m["legacy"]["r2_std"],
            },
            "b_gamma_max_only": {
                "description": (
                    "Component-0 (gamma_max) foldwise R^2 from the same "
                    "3-output gamma_peak Ridge OOF predictions "
                    "(multioutput='raw_values'[:, 0]); not a separately trained "
                    "single-output model."
                ),
                "component_index": GAMMA_MAX_INDEX,
                "component_name": GAMMA_PEAK_COMPONENTS[GAMMA_MAX_INDEX],
                "r2_mean": panel_b_r2_mean,
                "r2_std": panel_b_r2_std,
                "r2_folds": gamma_max_folds,
            },
            "gamma_peak_uniform_average_all_components": {
                "description": (
                    "Foldwise uniform-average R^2 over all 3 gamma_peak "
                    "components (gamma_max, ky_at_peak, omega_at_peak)."
                ),
                "r2_mean": gamma_peak_uniform_mean,
                "r2_std": gamma_peak_uniform_std,
                "r2_folds": gp_m["r2_uniform_average_folds"],
                "legacy_pooled_r2_mean": gp_m["legacy"]["r2_mean"],
                "legacy_pooled_r2_std": gp_m["legacy"]["r2_std"],
            },
        },
        "targets": {
            t: {mt: results[t][mt] for mt in results[t]} for t in results
        },
        "font_warnings": font_warnings,
        "outputs": {"pdf": str(pdf_out), "png": str(png_out)},
        "metric_correction_note": (
            "Primary multi-output scores use sklearn.metrics.r2_score with "
            "multioutput='uniform_average'. Manuscript values from v1 used the "
            "legacy pooled ratio stored under each target's ridge/mlp['legacy']."
        ),
    }
    OUTJSON.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", OUTJSON)
    if font_warnings:
        for w in font_warnings:
            print("font warning:", w, file=sys.stderr)
    else:
        print("font warnings: none (Times New Roman available)")


if __name__ == "__main__":
    main()
