"""Step 2: COSTA graph loading, occupancy field, query sampling, dataset.

Minimal reimplementation of the data pipeline of VesselTok
(official: implicit_fn_attempt/im_dataset/sampling_utils.py and
individual_datasets/AbstractDataset.py).
"""
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
from scipy.spatial import cKDTree
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

PSEUDO_RADIUS = 0.016   # paper Sec. 4.6
N_QUERIES = 2048        # official: sampling_points
SURFACE_BAND = 0.05     # official: surface_band


# ---------- 2a: load a graph ----------
def load_graph(path):
    """Load a .vtp centerline graph. Returns points (N, 3) in [-1, 1] and edges (E, 2)."""
    mesh = pv.read(str(path))
    points = np.asarray(mesh.points, dtype=np.float64)
    lines = mesh.lines.reshape(-1, 3)
    assert (lines[:, 0] == 2).all(), "expected every line to be a 2-point edge"
    edges = lines[:, 1:].astype(np.int64)

    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (lo + hi) / 2
    scale = ((hi - lo) / 2).max()
    points = (points - center) / scale
    return points.astype(np.float32), edges


def read_split(split_dir, data_dir, name):
    """name = 'train', 'val' or 'test' -> list of .vtp paths"""
    names = (Path(split_dir) / f"costa_{name}.txt").read_text().split()
    return [Path(data_dir) / n for n in names]


# ---------- 2b: occupancy field (paper Eq. 1) ----------
def graph_distance(query, points, edges, k=5):
    """Distance from each query point to the closest edge or node of the graph."""
    p0, p1 = points[edges[:, 0]], points[edges[:, 1]]
    d_node, _ = cKDTree(points).query(query, k=1)
    _, cand = cKDTree((p0 + p1) / 2).query(query, k=k)
    a, b = p0[cand], p1[cand]
    ab = b - a
    t = np.einsum("qkj,qkj->qk", query[:, None] - a, ab)
    t = t / np.maximum(np.einsum("qkj,qkj->qk", ab, ab), 1e-12)
    closest = a + np.clip(t, 0.0, 1.0)[..., None] * ab
    d_edge = np.linalg.norm(query[:, None] - closest, axis=2).min(axis=1)
    return np.minimum(d_node, d_edge)


def occupancy(query, points, edges, r=PSEUDO_RADIUS):
    """1 if the point is within r of the graph, else 0."""
    return (graph_distance(query, points, edges) <= r).astype(np.float32)


# ---------- 2c: query sampling + augmentation ----------
def sample_queries(points, edges, n=N_QUERIES, rng=None):
    """25% on-surface, 25% off-surface, 50% uniform (official surface_occupancy_sampling)."""
    rng = rng if rng is not None else np.random.default_rng()
    n_on = n_off = n // 4
    n_uni = n - n_on - n_off
    idx = rng.integers(0, len(points), n_on + n_off)
    on = points[idx[:n_on]] + rng.normal(0, 0.005, (n_on, 3))
    off = points[idx[n_on:]] + rng.normal(0, SURFACE_BAND, (n_off, 3))
    uni = rng.uniform(-1, 1, (n_uni, 3))
    queries = np.concatenate([on, off, uni]).astype(np.float32)
    return queries, occupancy(queries, points, edges)


def random_rotation(rng, max_deg=15):
    ax, ay, az = np.deg2rad(rng.uniform(-max_deg, max_deg, 3))
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def augment(points, queries, rng=None):
    """Same rotation + small shift + random flip for graph points and queries."""
    rng = rng if rng is not None else np.random.default_rng()
    com = points.mean(axis=0)
    R = random_rotation(rng)
    shift = rng.normal(0, 0.001, 3)
    p = (points - com) @ R + com + shift
    q = (queries - com) @ R + com + shift
    if rng.uniform() < 0.5:
        axis = rng.integers(0, 3)
        p[:, axis] *= -1
        q[:, axis] *= -1
    return p.astype(np.float32), q.astype(np.float32)


# ---------- 2d: dataset + batching ----------
class COSTADataset(Dataset):
    """One item = one graph + 2048 query points with occupancy labels."""

    def __init__(self, split, data_dir, split_dir, augment_data=None):
        self.split = split
        self.augment_data = (split == "train") if augment_data is None else augment_data
        self.files = read_split(split_dir, data_dir, split)
        self.graphs = [load_graph(f) for f in self.files]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        points, edges = self.graphs[idx]
        rng = np.random.default_rng() if self.split == "train" else np.random.default_rng(idx)
        queries, labels = sample_queries(points, edges, rng=rng)
        if self.augment_data:
            points, queries = augment(points, queries, rng)
        return {
            "points": torch.from_numpy(points),
            "queries": torch.from_numpy(queries),
            "labels": torch.from_numpy(labels),
            "name": self.files[idx].name,
        }


def collate(batch):
    """Pad graphs to the largest in the batch; padding_mask = True where padding."""
    pts = [b["points"] for b in batch]
    lengths = torch.tensor([len(p) for p in pts])
    points = pad_sequence(pts, batch_first=True, padding_value=0.0)
    padding_mask = torch.arange(points.shape[1])[None, :] >= lengths[:, None]
    return {
        "points": points,
        "padding_mask": padding_mask,
        "queries": torch.stack([b["queries"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "names": [b["name"] for b in batch],
    }