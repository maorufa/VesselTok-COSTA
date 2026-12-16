"""Compare true vessels with the model's prediction on validation graphs.

Top two rows: a thin slab |z| < 0.08 (vessels that leave the slab look cut).
Bottom two rows: the full depth (all z), which shows the whole vessel tree.
Both are maximum projections along z.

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
n = 192
xs = np.linspace(-1, 1, n)
VIEWS = [("slab |z| < 0.08", np.linspace(-0.08, 0.08, 9)),
         ("full depth", np.linspace(-1, 1, 96))]   # z step 0.021 < tube width 0.032


def make_grid(zs):
    X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
    return np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)


fig, axes = plt.subplots(4, 3, figsize=(13, 17))
for col, idx in enumerate([0, 5, 10]):
    points, edges = ds.graphs[idx]
    p = torch.from_numpy(points)[None].to(device)
    mask = torch.zeros(1, len(points), dtype=torch.bool, device=device)
    with torch.no_grad():
        z, mean, logvar, kl = model.encoder(p, mask, random_start=False)

    for v, (name, zs) in enumerate(VIEWS):
        grid = make_grid(zs)
        truth = occupancy(grid, points, edges).reshape(n, n, len(zs)).max(axis=2)
        with torch.no_grad():
            chunks = [model.decoder(mean, torch.from_numpy(c)[None].to(device))
                      for c in np.array_split(grid, max(1, len(grid) // 2**18))]
        prob = torch.sigmoid(torch.cat(chunks, dim=1)).cpu().numpy().reshape(n, n, len(zs)).max(axis=2)

        axes[2 * v, col].imshow(truth.T, origin="lower", cmap="gray")
        axes[2 * v, col].set_title(f"{ds.files[idx].stem}\nground truth, {name}" if v == 0
                                   else f"ground truth, {name}")
        axes[2 * v + 1, col].imshow(prob.T, origin="lower", cmap="magma", vmin=0, vmax=1)
        axes[2 * v + 1, col].set_title(f"model: probability of 'inside', {name}")

for ax in axes.flat:
    ax.axis("off")
fig.suptitle(f"{run.name}, epoch {ckpt['epoch'] + 1}: ground truth vs prediction "
             f"(rows 1-2: thin slab, rows 3-4: full depth)")
fig.tight_layout(rect=(0, 0, 1, 0.98))   # leave room for the title
fig.savefig(run / "slices.png", dpi=100)
print("saved", run / "slices.png")