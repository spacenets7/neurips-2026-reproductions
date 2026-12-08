"""Write mapping_all.csv (obs_date -> init -> lead) and GLO12-own-valid (unmatched, OceanBench-style) RMSEs for the main run."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
run = Path("results/main"); glo = Path(sys.argv[1])
m = []
for p in sorted((run / "cells" / "all").glob("*.json")):
    d = json.loads(p.read_text())
    m.append({"obs_date": d["obs_date"], "init": d["init"], "lead": d["lead"], "lead_day_index": d["lead_day_index"],
              "selected_observations": d["selected_observations"],
              "valid_0_5m": sum(r["count"] for r in d["records"] if r["depth_bin"] == "0-5m"),
              "valid_all_bins": sum(r["count"] for r in d["records"])})
m = pd.DataFrame(m).sort_values(["init", "lead"])
assert not m.duplicated(["obs_date", "init"]).any() and not m.duplicated(["init", "lead"]).any()
assert len(m) == 104 and m.init.nunique() == 52
m.to_csv(run / "mapping_all.csv", index=False)
# obs dates scored twice (as lead 1 of one init and lead 3 of another)? (should be none: 1 and 3 differ from 7k offsets)
print("obs dates:", m.obs_date.nunique(), "cells:", len(m))
out = {}
for lead in (1, 3):
    sse = n = sse_m = 0
    for f in glob.glob(str(glo / "*.csv.gz")):
        d = pd.read_csv(f)
        if int(d.lead_day.iloc[0]) + 1 != lead: continue
        g = d.dropna(subset=["glo12_value"])
        sse += ((g.glo12_value - g.observation_value) ** 2).sum(); n += len(g)
    out[lead] = {"glo12_own_valid_n": int(n), "glo12_own_valid_rmse": float(np.sqrt(sse / n))}
(run / "glo12_own_valid.json").write_text(json.dumps(out, indent=1)); print(out)
