# Radial stellar populations in MaNGA

English · [日本語](README.ja.md) · [Measurements](../../runs/scale-v1/README.md) · [PDF](manuscript.pdf) · [LaTeX](manuscript.tex) · [Environment](../../REPRODUCING.md)

![Recovery of simulated radial contrasts](figures/controls.png)

## Key Findings

Both libraries under all three weights give a higher outer intermediate-age mass fraction in 1,066 of 1,930 galaxies (55.2%, 95% interval 52.9–57.4%). For simulated nonzero contrasts where both fits agreed, 1,079 of 1,789 signs were correct (60.3%, 57.7–62.9%). Agreement alone leaves individual formation histories uncertain.

## Reproduction

After environment setup, run from the repository root to score the supplied fits, regenerate figures, audit the table and build the PDF.

```sh
.venv/bin/python scripts/68_sfh_scores.py
.venv/bin/python scripts/69_sfh_figures.py
.venv/bin/python scripts/70_sfh_audit.py
.venv/bin/python scripts/71_check_radial_paper.py
(cd paper/radial-histories && tectonic manuscript.tex)
```

For an optional refit, run the following first in a separate checkout. This downloads external templates and overwrites fit outputs.

```sh
.venv/bin/python scripts/53_fetch_firefly.py
.venv/bin/python scripts/73_fetch_synthesis.py
.venv/bin/python scripts/67_sfh_controls.py > runs/scale-v1/sfh_controls/run.log
.venv/bin/python scripts/67_sfh_controls.py --verify
```

Script 72 exported the supplied sample.csv and can be skipped. Earlier stages 26–66 require additional survey products and code from related projects.
