"""Group runs.csv by experiment, pool the seeds, and write mean and std to results/summary.csv."""
import re
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
df = pd.read_csv(root / "runs.csv")

def group(run: str) -> str:
    g = re.sub(r"_seed\d+", "", run).removesuffix("_40ep")
    return {"baseline": "tds", "tds": "tds", "gru": "bigru", "cnn_gru": "cnn_gru_2khz"}.get(g, g)

df["group"] = df["run"].map(group)
metrics = [c for c in df.columns if c[:4] in ("val_", "test")]
g = df.groupby("group")[metrics]
summary = g.mean().round(2).add_suffix("_mean").join(g.std(ddof=1).round(2).add_suffix("_std"))
summary.insert(0, "n_seeds", g.size())
summary.to_csv(root / "summary.csv")
pd.set_option("display.width", 200)
cols = ["n_seeds"] + [f"{m}_{s}" for m in ["val_CER", "test_CER"] for s in ["mean", "std"]] + \
       [f"val_{m}_mean" for m in ["SER", "IER", "DER"]]
print(summary[cols].to_string())
