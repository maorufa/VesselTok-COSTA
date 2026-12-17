"""Step 6: evaluation metrics of the paper (Table 1), computed on the outputs of reconstruct.py.

Per graph, following the official code (chinmay5/vessel_tok):
  - IoU     : voxel IoU of predicted vs ground-truth volume       (im_metrics/compute_recons_metric.py)
  - clDice  : centerline Dice of the two volumes                  (im_metrics/cl_dice.py)
  - Chamfer : ground-truth graph nodes vs predicted skeleton points, mean squared distance in both
              directions (pytorch3d chamfer_distance); like the official code, the skeleton is first
              rescaled to [-1, 1] with its own bounding box (load_scaled_vtp)
  - |Δβ0|, |Δβ1| : Betti-number errors of the skeletons; prediction holes filled, skeleton pieces
              smaller than 2 voxels removed, β0 with 26-connectivity, β1 from the Euler number
              (compute_betti_chars.py)

Usage:
    python evaluate.py outputs/official_test_512
Saves metrics.csv (per graph) in that folder and prints the means next to the paper's numbers.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree
from skimage.measure import euler_number, label
from skimage.morphology import skeletonize

from vesseltok.data import load_graph

DATA = "DATASET_BASE/VesselTok_Data_Release/all_centerlines"
PAPER = {"clDice": 77.26, "CD": 1.64, "b0": 26.81, "b1": 26.83}   # Table 1, COSTA
# Note: the paper does not state the unit/scale of CD in Table 1 (Table 2 reports CD ~0.005 for ATM
# while Table 1 reports 0.96), so we print our raw CD and do not compare it directly.


def cl_dice(pred, gt):
    t_prec = (pred & skeletonize(gt)).sum() / max(skeletonize(gt).sum(), 1)
    t_sens = (gt & skeletonize(pred)).sum() / max(skeletonize(pred).sum(), 1)
    return 2 * t_prec * t_sens / (t_prec + t_sens) if t_prec + t_sens > 0 else 0.0


def chamfer(a, b):
    """pytorch3d chamfer_distance: mean squared nearest distance a->b plus b->a."""
    return (cKDTree(b).query(a)[0] ** 2).mean() + (cKDTree(a).query(b)[0] ** 2).mean()


def bbox_normalize(p):
    lo, hi = p.min(axis=0), p.max(axis=0)
    return (p - (lo + hi) / 2) / ((hi - lo) / 2).max()


def clean_skeleton(volume, min_voxels=2):
    skel = skeletonize(volume)
    lab = label(skel, connectivity=3)
    keep = np.bincount(lab.ravel()) >= min_voxels
    keep[0] = False
    return keep[lab]


def betti(volume):
    """(β0, β1) of a 3D binary image: foreground 26-connected, background 6-connected."""
    v = np.pad(volume, 1).astype(np.uint8)
    b0 = label(v, connectivity=3, return_num=True)[1]
    b2 = label(1 - v, connectivity=1, return_num=True)[1] - 1
    return b0, b0 + b2 - euler_number(v, connectivity=3)


folder = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/official_test_512")
files = sorted(folder.glob("*.npz"))
print(f"{len(files)} graphs in {folder}")
rows = []
for n, f in enumerate(files, 1):
    d = np.load(f)
    res = int(d["res"])
    pred = np.unpackbits(d["pred"])[:res**3].reshape(res, res, res).astype(bool)
    gt = np.unpackbits(d["gt"])[:res**3].reshape(res, res, res).astype(bool)
    nodes, _ = load_graph(Path(DATA) / f"{f.stem}.vtp")

    iou = (pred & gt).sum() / max((pred | gt).sum(), 1)
    cld = cl_dice(pred, gt)
    cd = chamfer(nodes, bbox_normalize(d["skeleton"])) if len(d["skeleton"]) else np.nan
    b0_p, b1_p = betti(clean_skeleton(binary_fill_holes(pred)))
    b0_g, b1_g = betti(clean_skeleton(gt))
    rows.append(dict(graph=f.stem, iou=iou, cldice=cld, chamfer=cd, b0_pred=b0_p, b0_gt=b0_g,
                     b1_pred=b1_p, b1_gt=b1_g, b0_err=abs(b0_p - b0_g), b1_err=abs(b1_p - b1_g)))
    print(f"[{n}/{len(files)}] {f.stem}: clDice {cld:.3f}, CD {cd:.5f}, "
          f"β0 {b0_p}/{b0_g}, β1 {b1_p}/{b1_g}")

with open(folder / "metrics.csv", "w") as out:
    out.write(",".join(rows[0]) + "\n")
    for r in rows:
        out.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")


def mean(key):
    return np.nanmean([r[key] for r in rows])


print(f"\n{'metric':<12}{'ours':>10}{'paper':>10}")
print(f"{'clDice (%)':<12}{mean('cldice') * 100:>10.2f}{PAPER['clDice']:>10.2f}")
print(f"{'CD (raw)':<12}{mean('chamfer'):>10.5f}{PAPER['CD']:>10.2f}  (paper's unit not stated)")
print(f"{'|Δβ0|':<12}{mean('b0_err'):>10.2f}{PAPER['b0']:>10.2f}")
print(f"{'|Δβ1|':<12}{mean('b1_err'):>10.2f}{PAPER['b1']:>10.2f}")
print(f"{'IoU (%)':<12}{mean('iou') * 100:>10.2f}{'-':>10}")
print("saved", folder / "metrics.csv")