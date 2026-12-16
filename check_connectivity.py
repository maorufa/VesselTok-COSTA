"""Check the connectivity of the COSTA ground-truth graphs (raw files vs. our loader).

Answers: "are the ground-truth vessels disconnected because of our preprocessing?"
For every COSTA graph it
  1. counts connected components in the RAW .vtp file (pyvista only, no project code),
  2. loads the same file with our loader (vesseltok.data.load_graph) and checks that
     nodes, edges and components are unchanged, and that normalization is only a shift + scale,
  3. measures how far each small piece is from the largest one (in the file's units, mm).

Usage:
    python check_connectivity.py
Saves results/connectivity/connectivity.csv (one row per graph) and prints a summary.
"""
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from vesseltok.data import load_graph, read_split

DATA = "DATASET_BASE/VesselTok_Data_Release/all_centerlines"
OUT = Path("results/connectivity")


def components(n_points, edges):
    adj = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n_points, n_points))
    return connected_components(adj, directed=False)


rows = []
for split in ["train", "val", "test"]:
    for path in read_split("splits", DATA, split):
        # 1. raw file, read directly
        mesh = pv.read(str(path))
        raw_points = np.asarray(mesh.points, dtype=np.float64)
        raw_edges = mesh.lines.reshape(-1, 3)[:, 1:]
        n_raw, labels = components(len(raw_points), raw_edges)

        # 2. our loader
        points, edges = load_graph(path)
        n_ours, _ = components(len(points), edges)
        same_graph = (len(points) == len(raw_points) and np.array_equal(edges, raw_edges)
                      and n_ours == n_raw)
        # normalization = shift + one scale  ->  all edge lengths scale by the same factor
        d_raw = np.linalg.norm(raw_points[edges[:, 0]] - raw_points[edges[:, 1]], axis=1)
        d_ours = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
        ratio = d_ours / np.maximum(d_raw, 1e-9)
        only_scaled = np.allclose(ratio[d_raw > 1e-6], ratio[d_raw > 1e-6].mean(), rtol=1e-3)

        # 3. gap from every small piece to the largest piece
        sizes = np.bincount(labels)
        main = sizes.argmax()
        tree = cKDTree(raw_points[labels == main])
        gaps = [tree.query(raw_points[labels == c])[0].min() for c in range(n_raw) if c != main]

        rows.append(dict(graph=path.stem, split=split, nodes=len(raw_points), edges=len(raw_edges),
                         components=n_raw, largest_frac=sizes.max() / len(raw_points),
                         median_gap_mm=float(np.median(gaps)) if gaps else 0.0,
                         loader_unchanged=bool(same_graph and only_scaled)))

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "connectivity.csv", "w") as f:
    f.write(",".join(rows[0]) + "\n")
    for r in rows:
        f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")

comp = np.array([r["components"] for r in rows])
frac = np.array([r["largest_frac"] for r in rows])
gap = np.array([r["median_gap_mm"] for r in rows if r["components"] > 1])
ok = sum(r["loader_unchanged"] for r in rows)
print(f"graphs checked:                       {len(rows)}")
print(f"loader keeps nodes/edges/components:  {ok} of {len(rows)}")
print(f"components per graph:                 median {np.median(comp):.0f}, mean {comp.mean():.1f}, "
      f"min {comp.min()}, max {comp.max()}")
print(f"graphs that are a single component:   {(comp == 1).sum()} of {len(rows)}")
print(f"largest component, share of nodes:    median {np.median(frac) * 100:.0f}%")
print(f"gap from small pieces to main tree:   median {np.median(gap):.1f} mm")
print("saved", OUT / "connectivity.csv")