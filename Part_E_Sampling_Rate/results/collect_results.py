"""Collect final val/test metrics from run logs into results/runs.csv.

Each log's last 'val/...' and 'test/...' values are those of the best-val
checkpoint evaluated after training (train.py runs val + test at the end)."""
import csv, re, sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
pat = re.compile(r"'(val|test)/(CER|IER|DER|SER)': ([0-9.]+)")
# The first TDS run predates the metrics.py insert/delete fix: swap IER/DER.
SWAPPED = {"baseline_40ep"}

rows = []
for log in sorted(root.glob("*_40ep.log")):
    vals = {}
    for split, m, v in pat.findall(log.read_text(errors="ignore")):
        vals[f"{split}_{m}"] = float(v)  # keep last occurrence
    if "test_CER" not in vals:
        continue
    if log.stem in SWAPPED:
        for s in ("val", "test"):
            vals[f"{s}_IER"], vals[f"{s}_DER"] = vals[f"{s}_DER"], vals[f"{s}_IER"]
    rows.append({"run": log.stem, **{k: round(v, 3) for k, v in sorted(vals.items())}})

out = root / "results" / "runs.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} runs -> {out}")
for r in rows:
    print(f"{r['run']:38s} val {r['val_CER']:6.2f}  test {r['test_CER']:6.2f}")
