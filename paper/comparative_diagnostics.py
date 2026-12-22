"""Reproduce the comparative lag-one correlations directly from archived predictions."""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
records = []
for name in ("cavari", "wooldridge"):
    data = pd.read_csv(BASE.parent / "benchmarks" / "gift_geodesic_benchmark"
                       / "results" / name / "predictions_and_trajectories.csv")
    for split in ("train", "validation", "test"):
        d = data[data["split"] == split].copy()
        # Only adjacent original observations within the same administration and split.
        mask = d.raw_index.diff().eq(1) & d.group.eq(d.group.shift())
        records.append({
            "dataset": name, "split": split, "n": len(d),
            "declines": int(d.y.sum()), "adjacent_pairs": int(mask.sum()),
            "info_lag1_corr": d.loc[mask, "info"].corr(d["info"].shift()[mask]),
            "economic_coordinate_lag1_corr": d.loc[mask, "x0"].corr(d["x0"].shift()[mask]),
            "mean_bending_norm": d.bending_norm.mean(),
            "max_bending_norm": d.bending_norm.max(),
        })
out = pd.DataFrame(records)
out.to_csv(BASE / "diagnostics.csv", index=False)
print(out.to_string(index=False))
