"""Export the fields needed for the radial-history paper from the local full run."""

from pathlib import Path

import pandas as pd

run = Path(__file__).resolve().parents[1] / "runs/scale-v1"
fields = [
    "mangaid",
    "block",
    "fold",
    "sigma",
    "z",
    "ba",
    "mixed",
    "all_fixed_flip",
    "six_sign",
    "miles_equal",
    "mastar_equal",
    "miles_area",
    "mastar_area",
    "miles_mass",
    "mastar_mass",
    "young_inner",
    "young_outer",
    "metal",
    "metal_grad",
    "ebv_inner",
    "ebv_outer",
    "snr_inner",
    "snr_outer",
]
if __name__ == "__main__":
    d = pd.read_parquet(run / "sfh_truth/imaging.parquet", columns=fields)
    assert d.mangaid.is_unique and len(d) == 1930 and d.block.nunique() == 118
    d.to_csv(run / "sfh_controls/sample.csv", index=False)
