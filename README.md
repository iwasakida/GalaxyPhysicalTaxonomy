# GalaxyPhysicalTaxonomy — Beyond the Hubble Sequence

**Shared and Private Multimodal Representations of 273,000 DESI DR1 BGS and Legacy Surveys DR9 Galaxies**

**[Read the Paper (PDF)](paper/manuscript.pdf)** · [LaTeX Source](paper/manuscript.tex) · [Paper Figures & Tables](paper/README.md) · [Reproduction Guide](REPRODUCING.md)

## Overview

This repository implements and evaluates a physics-informed multimodal representation framework that factorizes Legacy Surveys DR9 \(grz\) linear-flux galaxy cutouts (`128×128`, `0.262″/px`) and DESI DR1 Bright Galaxy Survey (BGS) optical spectroscopy into:

- **Shared coordinates (`c`, 4D)** — physical properties jointly expressed in imaging and spectroscopy (stellar mass, age, velocity dispersion, quiescence, Hubble T-Type, Sérsic $n$).
- **Image-private coordinates (`u_img`, 4D)** — pure 2D structural variance orthogonal to spectroscopy (CAS asymmetry $A$, clumpiness $S$, Gini, concentration $C$, $M_{20}$).
- **Spectrum-private coordinates (`u_spec`, 4D)** — spectral variance orthogonal to visual structure (dust optical depth, residual line/continuum variations).

All splits are strictly sky-disjoint by HEALPix pixel (**243,195** train, **29,076** validation, **929** pre-registered one-shot test galaxies across 597 unseen sky blocks, plus **149** isolated external MaNGA DR17 IFU galaxies).

## Key Findings

1. **Multimodal integration beats single modalities, while linear CCA gains vanish at scale:** On full validation (`N=5,716`) and frozen test (`N=172`), combining imaging and spectroscopy (`D_concat`: 0.1049 / 0.0997 dex) beats both image-only (`0.1256 / 0.1207`) and spectrum-only (`0.1268 / 0.1294`), whereas linear CCA + residuals shrinks from `+0.0076` dex at `N=1,024` to `+0.00000` dex at `N=243,195`.
2. **Compact 12D nonlinear factorization (`SharedPrivateNetV2`) beats 44D concatenation on four physical diagnostics:** Across `29,076` validation galaxies (`1,305` sky blocks), 12D `V2_joint` significantly improves stellar age (`+0.058 Gyr`), sSFR (`+0.017 dex`), dust attenuation (`+0.003`), and $D_n4000$ (`+0.0037`). On the frozen test set (`921` queries, 9.0% chance), bidirectional Recall@10 reaches **47.2% / 47.0%** (vs. 26.6% / 26.7% for CCA).
3. **High-accuracy image-only transfer:** On 929 unseen test galaxies, `c_img` predicts spectroscopic shared coordinates `c_spec` with **$R^2 = 0.933$** (`c_img -> c`: **$R^2 = 0.983$**), and image-only 10-component GMM agreement reaches **68.1%** (**93.4%** for confidence $\ge 0.85$).
4. **Continuous manifold & morphological disentanglement:** Intrinsic 2NN dimensionality is **8.22** (paired) / **3.98** (shared) with no reproducible discrete cluster optimum ($k=1\text{--}10$). `u_img` isolates CAS asymmetry ($R^2=0.532$), clumpiness ($0.391$), and Gini ($0.352$), while `c` captures velocity dispersion ($0.601$), quiescence ($0.652$), and external MaNGA T-Type ($0.536$).
5. **Azimuthal phase-scrambling ablation:** Disrupting spiral-arm and bar phases across elliptical rings on a `64×64` residual CNN (`N=3,000` train / `1,000` val, 3 seeds) yields no statistically significant degradation on stellar mass, sSFR, or $D_n4000$—demonstrating that radial color and surface-brightness profiles dominate at DR9 ground-based seeing.

## Repository Layout

- `paper/` — LaTeX manuscript (`manuscript.tex`), compiled PDF (`manuscript.pdf`), vector figures (`figures/`), and bundled aggregate result tables (`tables/`).
- `scripts/` — End-to-end reproducible pipeline (`01_manifest.py` through `25_plot_paper_figures.py`).
- `configs/` — YAML specifications for pilot (`pilot.yaml`) and full-scale (`scale.yaml`) runs.
- `tests/` — Automated unit test suite (`14` tests passing via `pytest`).
- `REPRODUCING.md` — Step-by-step reproduction instructions.
- `DATABASE.md`, `LITERATURE.md`, `RESULTS.md`, `HANDOFF.md`, `SCALE_HANDOFF.md` — Technical documentation and experiment logs (Japanese).
