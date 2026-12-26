# GalaxyPhysicalTaxonomy — Beyond the Hubble Sequence

**Shared and Private Multimodal Representations of 273,000 DESI DR1 BGS and Legacy Surveys DR9 Galaxies**

**English** | [日本語 (Japanese)](README.ja.md)

> **Paper (Quick Access):** [**Open Manuscript PDF (`paper/manuscript.pdf`)**](paper/manuscript.pdf) · [LaTeX Source (`paper/manuscript.tex`)](paper/manuscript.tex) · [Figures & Tables (`paper/README.md`)](paper/README.md) · [Reproduction Guide (`REPRODUCING.md`)](REPRODUCING.md)

![Bidirectional real-galaxy atlas pairing Legacy Surveys DR9 grz cutouts with DESI DR1 optical spectra](paper/figures/fig3_bidirectional_atlas.png)

---

## Data Used

- **Paired DESI DR1 BGS + Legacy Surveys DR9 imaging**: **273,200** nearby galaxies ($0.03 \le z < 0.15$) pairing 6D DESI spectral VAE posterior means with $128\times 128$ ($0.262''/\mathrm{px}$) DR9 $grz$ linear-flux FITS cutouts (global $\operatorname{arcsinh}$ stretch preserving absolute luminosity and color; strict WCS $\le 0.25\,\mathrm{px}$ and missing-pixel $\le 3\%$ gates).
- **Sky-disjoint HEALPix partitions**: **243,195** training, **29,076** validation (1,305 sky blocks), and a pre-registered one-shot frozen test set of **929** galaxies across **597** unseen sky blocks (0 ID or HEALPix overlap).
- **Physical & morphological benchmarks**: DESI DR1 BGS Group Catalog stellar mass (`group_logmstar`: 48,282 train / 5,716 val / 172 test), FastSpecFit v4.0 diagnostics ($N=29,076$), non-parametric CAS / Gini / $M_{20}$ morphology ($N=3,000$ DR9 $r$-band cutouts), plus an isolated external **MaNGA DR17 IFU** sample (**149** galaxies across 57 sky/group blocks, matched to MaNGA Visual Morphology).

## Methodology

- **Physics-informed Shared–Private factorization (`SharedPrivateNetV2`)**: A dual-branch encoder (4-stage residual CNN on $6\times 32\times 32$ masked cutouts + photometric MLP for imaging; 3-layer MLP for 6D spectra) maps each galaxy into unconstrained continuous coordinates:
  - **Shared (`c`, 4D)**: Physical state jointly encoded in imaging and spectroscopy.
  - **Image-private (`u_img`, 4D)**: Pure 2D morphological structure orthogonal to spectra.
  - **Spectrum-private (`u_spec`, 4D)**: Spectral variance orthogonal to visual appearance.
- **Scale-preserving alignment**: Uses symmetric InfoNCE contrastive loss only after separate projection heads, paired with direct Euclidean MSE alignment $\|c_{\mathrm{img}}-c_{\mathrm{spec}}\|_2^2$, self/cross-modal reconstruction, scale-invariant cross-correlation orthogonality, and a VICReg variance floor (avoiding hyperspherical norm collapse).
- **Fair readout & azimuthal ablation**: All representations are compared under identical train-fit Ridge regressors ($\alpha=10$) with 2,000 HEALPix block-bootstrap intervals, plus matched elliptical annular phase-scrambling ablations on a $64\times 64$ residual CNN.

## Key Findings

![Manifold structure, physical-morphological disentanglement, and image-only transfer of SharedPrivateNetV2](paper/figures/fig2_disentanglement_morphology.png)

- **Multimodal fusion beats single modalities, while linear CCA gains vanish at scale**: Combining imaging and spectroscopy (`D_concat`: 0.1049 val / 0.0997 test dex) outperforms both image-only (0.1256 / 0.1207) and spectrum-only (0.1268 / 0.1294) on `group_logmstar`, whereas linear CCA + residuals shrinks monotonically from `+0.0076` dex at $N=1,024$ to `+0.00000` dex at $N=243,195$.
- **Compact 12D nonlinear factorization beats 44D concatenation on four diagnostics**: Across 29,076 validation galaxies, 12D `V2_joint` significantly improves stellar age (**+0.058 Gyr**), sSFR (**+0.017 dex**), dust attenuation (**+0.003**), and $D_{\mathrm{n}}4000$ (**+0.0037**). On the frozen test set ($N=921$ queries, 9.0% chance), bidirectional Recall@10 reaches **47.2% / 47.0%** (nearly doubling CCA's 26.6% / 26.7%).
- **High-accuracy image-only transfer**: Without spectra at inference, `c_img` predicts spectroscopic `c_spec` with **$R^2 = 0.933$** (`c_img -> c`: **$R^2 = 0.983$**) on 929 unseen test galaxies, achieving **68.1%** 10-component GMM agreement (**93.4%** at confidence $\ge 0.85$).
- **Continuous manifold & clean disentanglement**: Intrinsic 2NN dimensionality is **8.22** (paired) / **3.98** (shared) with no discrete cluster optimum ($k=1\text{--}10$). `u_img` isolates CAS asymmetry ($R^2=0.532$), clumpiness ($0.391$), and Gini ($0.352$), while `c` captures velocity dispersion ($0.601$), quiescence ($0.652$), MaNGA T-Type ($0.536$), and Sérsic $n$ ($0.615$).
- **Radial profiles dominate at DR9 seeing**: Disrupting spiral-arm and bar phases via elliptical annular phase-scrambling on a $64\times 64$ residual CNN yields no statistically significant degradation on $M_\star$, sSFR, or $D_{\mathrm{n}}4000$.

## Repository Structure & Reproduction

| Path | Contents |
| --- | --- |
| [`paper/`](paper/) | Manuscript PDF (`manuscript.pdf`), LaTeX source (`manuscript.tex`), figures, and aggregate tables |
| [`scripts/`](scripts/) | End-to-end reproducible pipeline (`01_manifest.py` through `25_plot_paper_figures.py`) |
| [`configs/`](configs/) & [`tests/`](tests/) | YAML specs (`pilot.yaml`, `scale.yaml`) and automated unit tests (`pytest`, 14 passing) |

See [`REPRODUCING.md`](REPRODUCING.md) for step-by-step reproduction instructions and [`paper/README.md`](paper/README.md) for the complete figure and table index.
