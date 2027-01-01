# Reproducing GalaxyPhysicalTaxonomy

For the [MaNGA draft](paper/radial-histories/README.md), follow section 1 below and then the linked instructions. The remaining sections concern DESI.

## 1. Environment & Tests

Install [uv](https://docs.astral.sh/uv/) and Python 3.12:

```sh
uv venv --python 3.12
uv pip sync requirements.txt
# Only the full test suite and spectral refits need these external libraries (~34 MB).
.venv/bin/python scripts/73_fetch_synthesis.py
HOME=/tmp MPLCONFIGDIR=/tmp .venv/bin/python -m pytest -q
```

The 31 tests cover radial histories, mock recovery, coordinate/angular matching, int64 TARGETID preservation, WCS quality gates, mask-aware block pooling, regularized CCA, H I censoring bounds, annular phase-scrambling conservation, database indexing, and `SharedPrivateNetV2` forward/loss checks.

## 2. Rebuild the Manuscript PDF

With [Tectonic](https://tectonic-typesetting.github.io/) (or a standard TeX Live / MacTeX installation):

```sh
(cd paper && tectonic manuscript.tex)
```

All aggregate result tables are bundled under `paper/tables/` and the compiled vector figures under `paper/figures/`.

## 3. Full Pipeline (From DESI + Legacy Surveys DR9)

The full pipeline expects the sibling `GalaxySpectra-VAE` DESI DR1 BGS outputs (`objects.parquet`, `latent_coordinates.parquet`, `physical_catalog.parquet`, `splits.parquet`, and `spectra/*.npz`) beside this repository, plus official BGS Group v1.0 and MaNGA DR17 catalogs cached under `data/raw/`.

```sh
# 1. Manifest & external isolation
.venv/bin/python scripts/01_manifest.py --config configs/scale.yaml

# 2. Acquire DR9 128x128 grz linear FITS and index into SQLite (~55 GB)
.venv/bin/python scripts/09_acquire_scale.py --config configs/scale.yaml --reuse-pilot
.venv/bin/python scripts/16_database.py --config configs/scale.yaml

# 3. External MaNGA DR17 radial labels & pixel validation
.venv/bin/python scripts/10_manga_labels.py --config configs/scale.yaml --retry-failed
.venv/bin/python scripts/12_manga_comparison.py --config configs/scale.yaml

# 4. Full-scale (243,195 train / 29,076 val) baselines & SharedPrivateNetV2 (3 seeds)
.venv/bin/python scripts/17_full_scale_benchmark.py --config configs/scale.yaml
.venv/bin/python scripts/18_improved_multimodal.py --config configs/scale.yaml --max-train 100000 --epochs 20 --patience 5 --seeds 42 43 44

# 5. Full-scale continuous taxonomy, morphology cross-match & azimuthal ablations
.venv/bin/python scripts/19_scale_taxonomy.py --config configs/scale.yaml
.venv/bin/python scripts/20_scale_ablation.py --config configs/scale.yaml --n-train 2000 --n-val 1000 --seeds 42 43 44
.venv/bin/python scripts/21_morphology_crossmatch.py --config configs/scale.yaml
.venv/bin/python scripts/22_cnn64_ablation.py --config configs/scale.yaml --n-train 3000 --n-val 1000 --epochs 22 --seeds 42 43 44

# 6. Pre-registered one-shot DESI test split evaluation (N=1,024 -> 929 ok)
.venv/bin/python scripts/23_freeze_test_manifest.py --config configs/scale.yaml
.venv/bin/python scripts/24_final_test_eval.py --config configs/scale.yaml --fetch --workers 4
.venv/bin/python scripts/24_final_test_eval.py --config configs/scale.yaml --evaluate

# 7. Paper figures and bundled tables
.venv/bin/python scripts/25_plot_paper_figures.py --config configs/scale.yaml
```

Raw FITS cutouts (`data/raw/`), intermediate run shards, and the 2.5 GB SQLite database (`runs/`) are excluded from Git via `.gitignore`.
