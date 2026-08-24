# MGKDB paper figure package

Frozen datasets, generator scripts, and figure files for the manuscript

> MGKDB: An IMAS-aligned multicode gyrokinetic simulation database for
> reproducible fusion turbulence modeling and data-driven analysis

submitted to *Fusion Engineering and Design*. This repository is the public
companion to the paper figures. It does **not** include the production MGKDB
archive (hosted at NERSC under managed access) or the MGKDB software
([Sophelio/MGKDB](https://github.com/Sophelio/MGKDB)).

All analysis here uses dated, fixed extracts. Re-querying the live database
will not reproduce these cohorts.

## Paper figures

| Manuscript figure | File in this repo | Generator |
|---|---|---|
| Architecture / record schema | `figures/mgkdb_consolidated_architecture_refined.pdf` | `analysis_scripts/Figure2-3Consolidated.py` |
| Database-centered lifecycle | `figures/generic_DB.pdf` | `analysis_scripts/generic_DB.pptx` (PowerPoint) |
| MongoDB Compass inspection | `figures/mgcompass_1.pdf` | screenshot (`figures/CompassGUI.png`) |
| Fingerprint UMAP | `figures/fingerprints_umap_v2.pdf` | `analysis_scripts/make_fingerprint_figures_v2.py` |
| Class-distance heat map | `figures/fingerprint_class_distances_v3.pdf` | `analysis_scripts/make_fingerprint_figures_v3.py` |
| Global / local coverage | `figures/mgkdb_global_local_coverage_v2.pdf` | `analysis_scripts/make_coverage_figure_v2.py` |
| Surrogate parity | `figures/surrogate_parity_v2.pdf` | `analysis_scripts/make_surrogate_figure_v2.py` |

PNG copies of the generated scientific figures are included beside the PDFs.

## Frozen data

| File | Role in the paper |
|---|---|
| `data/fingerprints_vif_drop.pkl` | July 2026 fingerprint cohort, \(N=6{,}053\) modes \(\times\) 38 features |
| `data/MGKDB_unified_parameters_20260426_154819.csv` | April 26, 2026 coverage extract, \(N=24{,}563\) GENE+CGYRO rows \(\times\) 13 parameters |
| `data/iter_portals.npz` | 50 nonlinear CGYRO operating points with TGLF targets from the ITER PORTALS campaign |

Quoted numerical results from the figure scripts are stored as
`analysis_scripts/*_numbers_v2.json` and `fingerprint_numbers_v3.json`.

## Reproducing the Python figures

From the repository root, with Python 3.11+ (3.13 was used for the committed
outputs):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Unix:    source .venv/bin/activate
pip install -r requirements.txt
```

Then:

```bash
python analysis_scripts/Figure2-3Consolidated.py \
  --output figures/mgkdb_consolidated_architecture_refined.pdf \
  --svg figures/mgkdb_consolidated_architecture_refined.svg

python analysis_scripts/make_fingerprint_figures_v2.py
python analysis_scripts/make_fingerprint_figures_v3.py
python analysis_scripts/make_coverage_figure_v2.py
python analysis_scripts/make_surrogate_figure_v2.py
```

`make_fingerprint_figures_v3.py` also writes `figures/fingerprints_umap_v3.*`,
which is **not** used in the manuscript (the paper uses the v2 UMAP together
with the v3 heat map).

The Compass panel is a screenshot of MongoDB Compass, not a generated plot.
The lifecycle schematic is drawn in PowerPoint (`generic_DB.pptx`); export
that deck to PDF to regenerate `generic_DB.pdf`.

UMAP is initialized with `random_state=42`, but embeddings can still differ
slightly across `umap-learn` / `numba` versions. The committed PDFs are the
manuscript versions.

## Color convention (UMAP)

Mode-class colors follow the FUSE (`TurbulentTransport.jl`) plotting
convention: ITG green, TEM orange, ETG blue, MTM red, KBM violet. In this
cohort ITG and TEM share a single `ITG_TEM` label, which is drawn in the ITG
green. Unknown modes are gray.

## What is not included

- The MGKDB production database and credentials
- Upstream ingestion / TGLF-execution pipelines that *created* these extracts
  (those require NERSC access, a TGLF build, and/or the TPED classifier)
- The manuscript source and supplementary TeX
- Conference slides

The MGKDB client and schema live at
[https://github.com/Sophelio/MGKDB](https://github.com/Sophelio/MGKDB).
