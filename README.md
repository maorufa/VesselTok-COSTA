# VesselTok on COSTA — a minimal reimplementation

A minimal reimplementation of the **VesselTok autoencoder** from

> C. Prabhakar, B. Wittmann, T. Amiranashvili, P. Büschl, E. de la Rosa, J. McGinnis, B. Wiestler, B. Menze, S. Shit.
> *VesselTok: Tokenizing Vessel-like 3D Biomedical Graph Representations for Reconstruction and Generation.*
> ECCV 2026. [arXiv:2603.18797](https://arxiv.org/abs/2603.18797) · official code: [chinmay5/vessel_tok](https://github.com/chinmay5/vessel_tok)

This repository contains **only the parts needed to train and test the VesselTok autoencoder**, and uses
**only the COSTA dataset** (cerebral vasculature from TOF-MRA). The generative model, link prediction,
radius regression, and baselines from the paper are out of scope.

> **Status:** work in progress, built step by step. See [Progress](#progress).

## Method in one paragraph

A vessel centerline graph (nodes + edges) is turned into a 3D **occupancy field**: every edge is a tube with a
fixed pseudo-radius `r = 0.016` (coordinates normalized to `[-1, 1]`), and a point is "inside" (1) if it lies
within `r` of an edge. The **encoder** takes the centerline points, picks `K = 512` query points with farthest
point sampling, gathers features with one cross-attention layer and 8 self-attention layers, and outputs a VAE
latent `Z ∈ R^{512×4}` (the *tokens*). The **decoder** (16 self-attention layers + cross-attention) predicts the
occupancy at any 3D query point. Training uses binary cross-entropy on occupancy + `1e-3 ×` KL divergence. At test
time the field is decoded on a grid, thresholded at 0.5, skeletonized, and turned back into a graph, then compared
to the ground truth with clDice, Chamfer distance, and Betti-number errors.

## Repository structure

```
notebooks/   Colab notebooks, one per step (data, model, training, evaluation)
splits/      COSTA train / val / test file lists (269 / 34 / 52)
```

## Data

COSTA centerline graphs come from the authors' data release on Hugging Face
([chinmay55/VesselTok-data](https://huggingface.co/datasets/chinmay55/VesselTok-data)).
The data is **not** included in this repository.

```bash
pip install -U huggingface_hub
hf download chinmay55/VesselTok-data VesselTok_Data_Release.zip --repo-type dataset --local-dir .
# only the centerline graphs are needed (0.23 GB), not the 33 GB precomputed query points
unzip VesselTok_Data_Release.zip "VesselTok_Data_Release/all_centerlines/*" -d DATASET_BASE
ls DATASET_BASE/VesselTok_Data_Release/all_centerlines/COSTA_*.vtp | wc -l   # expect 355
```

For Colab, the COSTA `.vtp` files are zipped and uploaded to Google Drive, then unzipped at the start of each notebook.

### Splits

[`splits/`](splits) holds the train / val / test file lists (**269 / 34 / 52** graphs). They are the COSTA entries
of the official `combined` split in the authors' repository, i.e. the same split used for the COSTA results in
Table 1 of the paper, so test numbers are directly comparable.

## Progress

- [x] COSTA splits from the official combined split
- [x] Step 2: graph loading, occupancy field (Eq. 1), query sampling, dataset
- [x] Step 3: model — Fourier encoding, encoder (FPS + cross/self-attention), VAE, decoder
- [x] Step 4: training
- [x] Step 5: inference — grid decoding, thresholding, skeletonization, graph extraction
- [x] Step 6: evaluation — clDice, Chamfer distance, |Δβ0|, |Δβ1|
- [x] Results on the COSTA test split

Reference numbers from the paper (Table 1, COSTA): clDice 77.26, CD 1.64, |Δβ0| 26.81, |Δβ1| 26.83.

## Results (laptop run, 300 epochs)

Trained on COSTA only (269 graphs), Mac M4, about 4 h, batch 8 × 4 accumulation, lr 5e-5.
The model was checked to give identical outputs to the official VesselTok code.

| | |
|---|---|
| Val BCE | 0.585 ("always outside") → 0.426 |
| Best val IoU | 0.285 (epoch 270) |

![Training curves](results/laptop_300/curves.png)
![Prediction vs ground truth](results/laptop_300/slices.png)

**Limitation:** reconstructions are still blurry. The paper trains for 24,000 epochs
(about 4 days on an A100), about 350× more updates than this run.

## Supervisor feedback and how it was addressed

After the 300-epoch run, two points came up in a meeting with my supervisor.

### 1. "Use the authors' trained weights to avoid the long training"

The authors released their trained Stage-1 VesselTok checkpoint in the same Hugging Face release
(`checkpoints/vessel_tok/best_model.pth`, 395 MB, epoch 18001, config `kl_d256_m512_l4`).
It was trained on the paper's *combined* dataset (8 anatomies, COSTA included). Our COSTA test
split is the same as theirs, so the test graphs were not used in training.

The official parameter names differ from ours (for example `cross_attend_blocks.0.fn.to_q` vs
`encoder.cross_attn.to_q`), but the computation is the same. [`convert_official.py`](convert_official.py)
renames the weights and checks that every one of them is loaded (all 320 tensors, none missing or unexpected).

```bash
hf download chinmay55/VesselTok-data --repo-type dataset \
    --include "checkpoints/vessel_tok/best_model.pth" --local-dir .
python convert_official.py checkpoints/vessel_tok/best_model.pth runs/official
python show_slices.py runs/official
```

**Result:** with the official weights, **our own model code** reconstructs sharp vessels that follow the
ground truth (bottom row), instead of the blur from our 300-epoch run:

![Official weights in our code](results/official/slices.png)

This shows that the reimplementation is correct, and that the blurry laptop result comes from
training length (about 2,400 updates vs. 18,000 epochs), not from a bug. The pretrained weights
will be used for inference and evaluation (steps 5–6) so the results can be compared with Table 1.

### 2. "The ground-truth vessels look disconnected — is the preprocessing wrong?"

**Investigated with [`check_connectivity.py`](check_connectivity.py): the preprocessing is not the cause.**
The script reads every raw `.vtp` file with pyvista alone, then loads it again with our loader
and compares them ([summary](results/connectivity/summary.txt), [per-graph table](results/connectivity/connectivity.csv)):

| Check (355 COSTA graphs) | Result |
|---|---|
| Loader keeps all nodes, edges and components (normalization = shift + scale only) | **355 / 355** |
| Connected components per graph (raw files) | median 6 (min 1, max 30) |
| Graphs that are a single component | 28 / 355 |
| Share of nodes in the largest component | median 95% |
| Distance from the small pieces to the main tree | median 5.5 mm |

So the small fragments are already in the original COSTA centerlines (short gaps in thin or faint
vessels from the centerline extraction), not created by our code.

**The figure was also misleading.** The old `slices.png` showed only a thin slab (|z| < 0.08), so vessels
leaving the slab looked cut. `show_slices.py` now also shows the full depth (rows 3–4 of the figure
above), where the ground truth is a connected tree and the model reproduces it.

We deliberately keep the ground truth unchanged (no merging of fragments), since the paper's
metrics, including |Δβ0|, are computed against the original graphs.

## Results on the COSTA test set (official pretrained weights)

52 test graphs, 512³ grid, threshold 0.5 ([`reconstruct.py`](reconstruct.py), [`evaluate.py`](evaluate.py));
metrics follow the authors' evaluation code. Per-graph values: [metrics.csv](results/official/metrics.csv).

| Metric | Ours | Paper (Table 1, COSTA) |
|---|---|---|
| clDice ↑ | **79.96** | 77.26 |
| Chamfer distance ↓ | 0.00205 (raw, squared) | 1.64 (unit not stated in the paper) |
| \|Δβ0\| ↓ | 35.63 | 26.81 |
| \|Δβ1\| ↓ | 51.85 | 26.83 |
| Voxel IoU | 45.56 | – |

**clDice is reproduced.** The Betti errors are higher. In almost every graph the prediction has more
components (thin vessels break into fragments; 47/52 graphs) and fewer loops (49/52) than the ground
truth. The loops are real structures of the ground-truth graphs, not an artifact of the evaluation:
the original COSTA graphs contain about 80 loops each, and the rendered ground-truth volume about 68,
since tubes of radius 0.016 fill in the smallest loops. The model closes most of the remaining small
loops as well, which matches the paper's observation that the pseudo-radius trades reconstruction
quality against loop preservation (Sec. 4.6, Fig. 7).
The paper computes Betti numbers on the graph extracted from the occupancy field (App. C.3), while the
released script (`compute_betti_chars.py`), which we follow, uses voxel skeletons and removes skeleton
pieces below a size threshold (2 voxels in its `main()`, 5 by default), so the exact protocol behind
Table 1 is unclear. We also use the latent mean and a fixed FPS start instead of random ones.
A sensitivity analysis of these evaluation settings is in progress.

## Citation

If you use this code, please cite the original VesselTok paper and the COSTA dataset:

```bibtex
@inproceedings{prabhakar2026vesseltok,
  title     = {VesselTok: Tokenizing Vessel-like 3D Biomedical Graph Representations for Reconstruction and Generation},
  author    = {Prabhakar, Chinmay and Wittmann, Bastian and Amiranashvili, Tamaz and B{\"u}schl, Paul and de la Rosa, Ezequiel and McGinnis, Julian and Wiestler, Benedikt and Menze, Bjoern and Shit, Suprosanna},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2026},
  note      = {arXiv:2603.18797}
}

@article{mou2024costa,
  title   = {COSTA: A Multi-center TOF-MRA Dataset and a Style Self-Consistency Network for Cerebrovascular Segmentation},
  author  = {Mou, Lei and Lin, Jinghui and Zhao, Yifan and Liu, Yonghuai and Ma, Shaodong and Zhang, Jiong and Lv, Wenhao and Zhou, Tao and Liu, Jiang and Frangi, Alejandro F. and Zhao, Yitian},
  journal = {IEEE Transactions on Medical Imaging},
  volume  = {43},
  number  = {12},
  pages   = {4442--4456},
  year    = {2024},
  doi     = {10.1109/TMI.2024.3424976}
}
```

## License

This reimplementation follows the license of the original VesselTok code:
[CC BY-NC 4.0](LICENSE) (non-commercial research and academic use, with attribution).
Users of the COSTA-derived data must also follow the COSTA dataset's own terms of use.
