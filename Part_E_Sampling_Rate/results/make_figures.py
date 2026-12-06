"""Draw the report figures (results/fig_*.pdf and .png) from results/summary.csv."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullFormatter

root = Path(__file__).resolve().parent
s = pd.read_csv(root / "summary.csv", index_col="group")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
})

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(root / f"fig_{name}.{ext}", dpi=200, bbox_inches="tight")

# ---- (e) sampling rate ------------------------------------------------------
rates = [250, 500, 1000, 2000]
groups = ["cnn_gru_250hz", "cnn_gru_500hz", "cnn_gru_1khz", "cnn_gru_2khz"]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))

for split, color, ls in [("val", BLUE, "-"), ("test", ORANGE, "--")]:
    m, e = s.loc[groups, f"{split}_CER_mean"], s.loc[groups, f"{split}_CER_std"]
    a.errorbar(rates, m, yerr=e, color=color, ls=ls, lw=2, marker="o", ms=5,
               capsize=3, label=f"{split}, anti-aliased")
    al = s.loc["cnn_gru_500hz_alias"]
    a.errorbar([545], [al[f"{split}_CER_mean"]], yerr=[al[f"{split}_CER_std"]],
               color=color, marker="x", ms=8, mew=2, capsize=3, ls="none",
               label=f"{split}, no anti-alias filter")
a.set_xscale("log"); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xticks(rates); a.set_xticklabels(["250", "500", "1k", "2k"])
a.set_xlabel("Sampling rate (Hz)"); a.set_ylabel("CER (%)")
a.set_title("(a) CER vs. sampling rate (CNN+GRU, 3 seeds)", fontsize=9, color=INK)
a.legend(fontsize=7, loc="upper right")

for m, color, name in [("SER", BLUE, "substitution"), ("DER", ORANGE, "deletion"),
                       ("IER", AQUA, "insertion")]:
    b.errorbar(rates, s.loc[groups, f"val_{m}_mean"], yerr=s.loc[groups, f"val_{m}_std"],
               color=color, lw=2, marker="o", ms=5, capsize=3, label=name)
b.set_xscale("log"); b.xaxis.set_minor_formatter(NullFormatter()); b.set_xticks(rates); b.set_xticklabels(["250", "500", "1k", "2k"])
b.set_xlabel("Sampling rate (Hz)"); b.set_ylabel("Val error rate (%)")
b.set_title("(b) Error breakdown (val)", fontsize=9, color=INK)
b.legend(fontsize=7, loc="center right")
fig.tight_layout(); save(fig, "sampling_rate")

# ---- (a) architectures ------------------------------------------------------
arch = [("tds", "TDS\n(baseline)"), ("bigru", "BiGRU"), ("cnn_gru_2khz", "CNN+GRU"),
        ("gru_uni_h448", "Uni-GRU\n(param-matched)*")]
fig, ax = plt.subplots(figsize=(4.6, 2.6))
x = range(len(arch)); w = 0.36
for i, (split, color) in enumerate([("val", BLUE), ("test", ORANGE)]):
    m = [s.loc[g, f"{split}_CER_mean"] for g, _ in arch]
    e = [0.0 if pd.isna(s.loc[g, f"{split}_CER_std"]) else s.loc[g, f"{split}_CER_std"] for g, _ in arch]
    pos = [p + (i - 0.5) * (w + 0.02) for p in x]
    ax.bar(pos, m, w, color=color, label=split)
    ax.errorbar([q for q, d in zip(pos, e) if d > 0], [v for v, d in zip(m, e) if d > 0],
                yerr=[d for d in e if d > 0], ls="none", ecolor=INK, lw=1, capsize=3)
    for q, v, d in zip(pos, m, e):
        ax.text(q, v + d + 0.6, f"{v:.1f}", ha="center", fontsize=7, color=INK)
ax.set_xticks(list(x)); ax.set_xticklabels([l for _, l in arch], fontsize=8)
ax.set_ylabel("CER (%)"); ax.legend(fontsize=7, loc="upper left")
ax.set_title("Architectures, 2 kHz (mean ± std over 3 seeds; *1 seed)", fontsize=9, color=INK)
fig.tight_layout(); save(fig, "architectures")
print("saved", sorted(p.name for p in root.glob("fig_*")))
