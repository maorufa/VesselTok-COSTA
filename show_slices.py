"""Compare true vessels with the model's prediction on thin slices of validation graphs.

Usage:
    python show_slices.py runs/laptop_300
Saves runs/laptop_300/slices.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from vesseltok.data import COSTADataset, occupancy
from vesseltok.model import VesselTok

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/laptop_300")
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

ckpt = torch.load(run / "best.pt", map_location=device)
model = VesselTok().to(device)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"checkpoint: epoch {ckpt['epoch'] + 1}, val IoU {ckpt['val_iou']:.3f}")

ds = COSTADataset("val", "DATASET_BASE/VesselTok_Data_Release/all_centerlines", "splits")

# a thin slab |z| < 0.08 on a 192 x 192 grid, shown as a max projection
n = 192
xs = np.linspace(-1, 1, n)
zs = np.linspace(-0.08, 0.08, 9)
X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
grid = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)

fig, axes = plt.subplots(2, 3, figsize=(13, 9))
for col, idx in enumerate([0, 5, 10]):
    points, edges = ds.graphs[idx]
    truth = occupancy(grid, points, edges).reshape(n, n, 9).max(axis=2)

    p = torch.from_numpy(points)[None].to(device)
    mask = torch.zeros(1, len(points), dtype=torch.bool, device=device)
    with torch.no_grad():
        z, mean, logvar, kl = model.encoder(p, mask, random_start=False)
        chunks = [model.decoder(mean, torch.from_numpy(c)[None].to(device)) for c in np.array_split(grid, 8)]
    prob = torch.sigmoid(torch.cat(chunks, dim=1)).cpu().numpy().reshape(n, n, 9).max(axis=2)

    axes[0, col].imshow(truth.T, origin="lower", cmap="gray")
    axes[0, col].set_title(f"{ds.files[idx].stem}\nground truth")
    axes[1, col].imshow(prob.T, origin="lower", cmap="magma", vmin=0, vmax=1)
    axes[1, col].set_title("model: probability of 'inside'")

for ax in axes.flat:
    ax.axis("off")
fig.suptitle(f"{run.name}, epoch {ckpt['epoch'] + 1}: true vessels (top) vs prediction (bottom), slab |z| < 0.08")
fig.tight_layout()
fig.savefig(run / "slices.png", dpi=100)
print("saved", run / "slices.png")