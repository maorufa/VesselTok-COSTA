"""Step 5: reconstruct the test graphs with a trained model.

For every graph in the split:
  1. encode the centerline points (deterministic FPS, latent = VAE mean),
  2. decode the occupancy on a res^3 grid over [-1, 1]^3, one x-slice at a time,
  3. threshold at logit 0 (= probability 0.5) -> predicted volume,
  4. skeletonize the predicted volume -> centerline points,
  5. build the ground-truth volume on the same grid (tubes of radius 0.016, paper Eq. 1).
Official equivalent: im_training/train_val.py (run_chunked_prediction) and
im_dataset/sampling_utils.py (extract_surface) in chinmay5/vessel_tok.

Usage:
    python reconstruct.py runs/official                 # test split, 512^3 (paper setting)
    python reconstruct.py runs/official --res 256 --limit 2   # quick check
Saves outputs/<run name>_<split>_<res>/<graph>.npz and summary.csv (voxel IoU per graph).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from skimage.morphology import skeletonize

from vesseltok.data import PSEUDO_RADIUS, graph_distance, load_graph, read_split
from vesseltok.model import VesselTok


def grid_axis(res):
    return np.linspace(-1, 1, res, dtype=np.float32)


@torch.no_grad()
def predict_volume(model, points, res, device):
    """Occupancy logits > 0 on a res^3 grid, decoded one x-slice (res^2 points) at a time."""
    p = torch.from_numpy(points)[None].to(device)
    mask = torch.zeros(1, len(points), dtype=torch.bool, device=device)
    z, mean, logvar, kl = model.encoder(p, mask, random_start=False)

    ax = grid_axis(res)
    Y, Z = np.meshgrid(ax, ax, indexing="ij")
    yz = np.stack([Y.ravel(), Z.ravel()], axis=1)
    per_call = max(1, 2**18 // res**2)                  # x-slices per decoder call
    volume = np.zeros((res, res, res), dtype=bool)
    for i in range(0, res, per_call):
        xs = ax[i:i + per_call]
        q = np.concatenate([np.column_stack([np.full(len(yz), x, np.float32), yz]) for x in xs])
        logits = model.decoder(mean, torch.from_numpy(q)[None].to(device))[0]
        volume[i:i + len(xs)] = (logits > 0).cpu().numpy().reshape(len(xs), res, res)
    return volume


def gt_volume(points, edges, res, r=PSEUDO_RADIUS):
    """Voxels whose centre is within r of the graph. Only voxels near the graph are tested."""
    h = 2 / (res - 1)
    # points along every edge, at most h/2 apart
    p0, p1 = points[edges[:, 0]], points[edges[:, 1]]
    steps = np.maximum(1, np.ceil(np.linalg.norm(p1 - p0, axis=1) / (h / 2))).astype(int)
    t = np.concatenate([np.linspace(0, 1, s + 1) for s in steps])
    seg = np.repeat(np.arange(len(edges)), steps + 1)
    samples = p0[seg] + t[:, None] * (p1 - p0)[seg]
    base = np.unique(np.rint((samples + 1) / h).astype(np.int64), axis=0)
    # every voxel within r + 1.5 voxels of a sample is a candidate
    k = int(np.ceil(r / h + 1.5))
    o = np.arange(-k, k + 1)
    off = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)
    off = off[np.linalg.norm(off, axis=1) <= r / h + 1.5]
    cand = np.unique((base[:, None] + off[None]).reshape(-1, 3), axis=0)
    cand = cand[((cand >= 0) & (cand < res)).all(axis=1)]
    inside = graph_distance((cand * h - 1).astype(np.float32), points, edges) <= r
    volume = np.zeros((res, res, res), dtype=bool)
    volume[tuple(cand[inside].T)] = True
    return volume


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / union if union else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="folder with best.pt, e.g. runs/official")
    ap.add_argument("--split", default="test")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="only the first N graphs")
    ap.add_argument("--data", default="DATASET_BASE/VesselTok_Data_Release/all_centerlines")
    ap.add_argument("--splits", default="splits")
    args = ap.parse_args()

    run = Path(args.run)
    out = Path("outputs") / f"{run.name}_{args.split}_{args.res}"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = VesselTok().to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device)["model"])
    model.eval()

    files = read_split(args.splits, args.data, args.split)[:args.limit]
    print(f"{len(files)} graphs, grid {args.res}^3, device {device} -> {out}")
    rows = []
    for n, path in enumerate(files, 1):
        t0 = time.time()
        points, edges = load_graph(path)
        pred = predict_volume(model, points, args.res, device)
        gt = gt_volume(points, edges, args.res)
        skel = np.argwhere(skeletonize(pred)).astype(np.float32) * (2 / (args.res - 1)) - 1
        np.savez_compressed(out / f"{path.stem}.npz", res=args.res,
                            pred=np.packbits(pred), gt=np.packbits(gt), skeleton=skel)
        rows.append((path.stem, iou(pred, gt), int(pred.sum()), int(gt.sum()), len(skel)))
        print(f"[{n}/{len(files)}] {path.stem}: IoU {rows[-1][1]:.3f}, "
              f"{len(skel)} skeleton points, {time.time() - t0:.0f} s")

    with open(out / "summary.csv", "w") as f:
        f.write("graph,iou,pred_voxels,gt_voxels,skeleton_points\n")
        f.writelines(f"{g},{i:.4f},{p},{t},{s}\n" for g, i, p, t, s in rows)
    print(f"mean voxel IoU {np.mean([r[1] for r in rows]):.3f} -> {out / 'summary.csv'}")