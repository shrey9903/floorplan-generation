"""Which constraint a failing layout breaks, per method (results/test.csv -> results/failure_modes_test.csv).
A failing layout can break several constraints, so rows do not sum to 100 %."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "results/test.csv")
for c in ("has_overlap", "all_ok"):
    df[c] = df[c].astype(str) == "True"
rows = []
for m, d in df.groupby("method"):
    f = d[~d.all_ok]
    rows.append({"method": m, "layouts": len(d), "failing": len(f),
                 "overlap_%": 100 * f.has_overlap.mean(), "connection_missed_%": 100 * (f.adj_sat < 1).mean(),
                 "door_detached_%": 100 * (f.door_sat < 1).mean(), "room_missing_%": 100 * (f.missing > 0).mean()})
out = pd.DataFrame(rows).round(1)
out.to_csv(ROOT / "results/failure_modes_test.csv", index=False)
print(out.to_string(index=False))
