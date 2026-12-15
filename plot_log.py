"""Step 4c: plot training curves from a run's log.csv.

Usage:
    python plot_log.py runs/laptop_300
Saves runs/laptop_300/curves.png
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/laptop_300")
rows = list(csv.DictReader(open(run / "log.csv")))
col = lambda name, rs=rows: [float(r[name]) for r in rs]
val = [r for r in rows if r["val_iou"] != ""]
epoch, val_epoch = [e + 1 for e in col("epoch")], [e + 1 for e in col("epoch", val)]
BASELINE = 0.585          # BCE of always predicting the base rate (27% inside)

fig, axes = plt.subplots(1, 4, figsize=(18, 4))

axes[0].plot(epoch, col("bce"), label="train")
axes[0].plot(val_epoch, col("val_bce", val), "o-", label="val")
axes[0].axhline(BASELINE, ls="--", c="gray", label="'always outside' level")
axes[0].set_title("Occupancy loss (BCE)")
axes[0].legend()

axes[1].plot(epoch, col("kl"))
axes[1].set_title("KL (weight 0.001)")

axes[2].plot(val_epoch, col("val_iou", val), "o-", c="tab:green")
axes[2].set_title("Val IoU of 'inside' (higher = better)")
axes[2].set_ylim(bottom=0)

axes[3].plot(epoch, col("lr"), c="tab:purple")
axes[3].set_title("Learning rate")

for ax in axes:
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)

title = f"{run.name}: {len(rows)} epochs"
if val:
    best = max(val, key=lambda r: float(r["val_iou"]))
    title += f"  |  best val IoU {float(best['val_iou']):.3f} at epoch {int(best['epoch']) + 1}"
fig.suptitle(title)
fig.tight_layout()
fig.savefig(run / "curves.png", dpi=120)
print(title)
print("saved", run / "curves.png")