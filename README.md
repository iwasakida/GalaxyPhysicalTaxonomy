# GalaxyPhysicalTaxonomy — Beyond the Hubble Sequence

**English** | [日本語 (Japanese)](README.ja.md)

> **DESI multimodal study** · [Paper PDF](paper/manuscript.pdf) · [LaTeX](paper/manuscript.tex) · [Figures and tables](paper/README.md) · [Reproduce](REPRODUCING.md)
>
> **MaNGA radial histories** · [Draft PDF](paper/radial-histories/manuscript.pdf) · [LaTeX](paper/radial-histories/manuscript.tex) · [Results](runs/scale-v1/sfh_controls/REPORT.md) · [Reproduce](paper/radial-histories/README.md)

![Matching galaxy images and spectra in both directions on the DESI test set](paper/figures/fig3_bidirectional_atlas.png)

What can a galaxy image tell us about its spectrum? How confidently can we infer where its intermediate-age stars reside? These studies pair DESI DR1 spectra with Legacy Surveys DR9 images and use spatially resolved MaNGA data to test the limits of those inferences.

## Key Findings

### DESI · Matching images and spectra

- **273,200 pairs** comprise 243,195 training, 29,076 validation and 929 frozen test galaxies in separate sky regions. The encoder learns four shared, four image-specific and four spectrum-specific coordinates. We measured residual correlations between the blocks. Their physical meanings can overlap.
- **Retrieval.** On 921 eligible test queries, the correct galaxy ranked in the top ten in 47.2% and 47.0% of searches in opposite directions. Linear CCA reached 26.6% and 26.7%, against a 9.0% chance level in the matched pools.
- **Stellar mass.** Direct feature concatenation had lower mean absolute error than the compact encoder on the 172 test galaxies with group-catalogue masses (0.0997 vs 0.1148 dex). The validation gain from CCA plus residuals over concatenation fell from 0.0076 dex at 1,024 training pairs to approximately zero at 243,195. [Learning curves](paper/tables/cca_paired_gains.csv) · [Test metrics](paper/tables/final_test_metrics.csv)
- **Spatial structure.** Scrambling azimuthal structure increased mass error in the linear image model. The interval for the change in the retrained convolutional network included zero. [Ablation](paper/figures/fig4_azimuthal_ablation.pdf)

### MaNGA · From a population trend to an individual decision

![Two stellar population fits and the frequency of a higher outer fraction under three weighting schemes](paper/radial-histories/figures/catalogue.png)

The original 149-galaxy comparison excluded the objects from image and multimodal training, but 131 contributed to spectral VAE pretraining. The expanded test uses **2,126 new galaxies** across 118 sky and group blocks. For the outer minus inner Dₙ4000 difference, concatenation had MAE 0.075553 and CCA plus residuals 0.076071. The paired gain was −0.000518 (95% block interval −0.000862 to −0.000225). [External validation](runs/scale-v1/manga_expanded/metrics.csv) · [Conditional axis tests](runs/scale-v1/axis_rotation/conditional.csv)

| Question | Sample and result |
| --- | --- |
| Is the fitted mass fraction in stars older than 0.1 and up to 1 Gyr higher outside? | In 1,066 of 1,930 observed galaxies, all six FIREFLY model and weighting combinations give an outer excess (55.2%, 95% interval 52.9–57.4%). |
| Does agreement imply a correct sign? | In 3,090 nonzero simulated pairs, two reduced FIREFLY fits agreed on 1,789 directions. Of those, 1,079 were correct (60.3%, 57.7–62.9%). |
| Can both fits assign a direction when the true contrast is zero? | Yes, in 426 of 770 simulated pairs (55.3%, 50.7–59.8%). No amplitude threshold met all three selection criteria in any training fold. |
| What do independent tracers suggest? | Of 356 catalogue reversals, 28 had matched annular measurements. In 23, both Hα/Hβ and W3/NUV were lower outside, consistent with weaker attenuation. |

The mock results depend on the injected histories, resolution and noise. They do not give a probability of correctness for a particular observed galaxy. The line and photometric tracers probe different timescales.

[Observed fractions](runs/scale-v1/sfh_controls/observed.csv) · [Recovery scores](runs/scale-v1/sfh_controls/scores.csv) · [Abstention tests](runs/scale-v1/sfh_controls/policy.csv) · [Annular checks](runs/scale-v1/ff_uv_ir/ring_checks.csv) · [Research website](https://iwasakida.github.io/research/#radial-histories)

## Repository structure and reproduction

| Path | Contents |
| --- | --- |
| [paper/](paper/) | DESI manuscript, figures and aggregate tables |
| [paper/radial-histories/](paper/radial-histories/) | MaNGA working paper, figure files and independent reproduction instructions |
| [runs/scale-v1/](runs/scale-v1/) | Selected derived measurements, simulation outputs and audit tables |
| [scripts/](scripts/) | DESI analysis 01–25, MaNGA follow-up 26–66, controls and release utilities 67–73 |
| [tests/](tests/) | Numerical and data-splitting tests |

Start with the [reproduction guide](REPRODUCING.md). The published tables suffice to rebuild the radial-history figures and check the paper's selection table. Survey images, pretrained networks and third-party template files are excluded.
