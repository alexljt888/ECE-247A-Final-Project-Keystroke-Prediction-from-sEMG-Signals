"""Summarize completed ablations and plot raw validation curves."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_part_b import EXPERIMENTS


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "logs/part_b/summary"
    output.mkdir(parents=True, exist_ok=True)
    runs = {"full_augmentation": root / "logs/part_a/tds_conv_ctc"}
    runs.update({name: root / "logs/part_b" / name for name in EXPERIMENTS})
    rows = []
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, run in runs.items():
        result_file = run / "results.json"
        if result_file.exists():
            result = json.loads(result_file.read_text())
            row = {"experiment": name}
            for phase in ("val", "test"):
                row.update(result[f"{phase}_metrics"][0])
            row["best_checkpoint"] = result["best_checkpoint"]
            rows.append(row)
        # Latest restart wins for duplicated epochs; ignore partial rows.
        points = {}
        files = sorted((run / "metrics").glob("version_*/metrics.csv"),
                       key=lambda p: int(p.parent.name.split("_")[-1]))
        for path in files:
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if row.get("val/CER") and row.get("epoch"):
                        points[int(float(row["epoch"])) + 1] = float(row["val/CER"])
        if points:
            epochs = sorted(points)
            ax.plot(epochs, [points[e] for e in epochs], label=name)
    if rows:
        with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    ax.set(xlabel="Epoch (1-based)", ylabel="Validation CER (%)",
           title="TDS input augmentation ablation")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "validation_cer.png", dpi=180)
    ax.set_ylim(0, 110)
    fig.savefig(output / "validation_cer_zoom.png", dpi=180)
    plt.close(fig)
    print(f"Saved summary: {output}")


if __name__ == "__main__":
    main()
