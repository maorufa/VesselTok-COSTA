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
- [ ] Step 4: training
- [ ] Step 5: inference — grid decoding, thresholding, skeletonization, graph extraction
- [ ] Step 6: evaluation — clDice, Chamfer distance, |Δβ0|, |Δβ1|
- [ ] Results on the COSTA test split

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
