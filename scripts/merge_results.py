"""Merge the two workers' outputs (results/test_mps.csv + test_cpu.csv, masks_mps/ + masks_cpu/)
into results/test.csv and results/masks/. Checks that every (plan, seed, method) appears once."""
import shutil
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
parts = [pd.read_csv(R / f"test{t}.csv") for t in ("_mps", "_cpu") if (R / f"test{t}.csv").exists()]
df = pd.concat(parts, ignore_index=True)
dup = df.duplicated(["plan", "seed", "method"]).sum()
assert dup == 0, f"{dup} duplicate rows"
df.to_csv(R / "test.csv", index=False)
(R / "masks").mkdir(exist_ok=True)
n = 0
for t in ("_mps", "_cpu"):
    for f in (R / f"masks{t}").glob("*.npz"):
        shutil.copy2(f, R / "masks" / f.name); n += 1
print(f"{len(df)} rows, {df.plan.nunique()} plans, methods {sorted(df.method.unique())}; {n} mask files")
print(df.groupby("method").size().to_string())
