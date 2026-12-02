# SN-Indoor: synthetic partial scans

SN-Indoor is the synthetic half of the CAPCM's training data (paper Table 2, "SN-Indoor + S2C-C", the pipeline's
completion model): simulated partial scans of every ShapeNetCore v2 CAD of 7 indoor synsets, 8 per CAD.
`scripts/build_snindoor.py` generates it. The code (`caoa/data/snindoor_generation.py`) is a port of the notebook
`ShapeNetAugmentation_3DV2026.ipynb` by Minhas Kamal (27 Feb 2025), verified to give byte-identical files (see
[Verification](#verification)). [`notebooks/sn_indoor_generation.ipynb`](../notebooks/sn_indoor_generation.ipynb) shows
each step on one CAD.

![SN-Indoor generation and loading](assets/sn_indoor.png)

## Two stages

**Generation, once.** The files on disk are a cache of the view sampling:

1. The CAD mesh (`models/model_normalized.obj`) is rotated at random: Euler angles about x, y and z, each uniform in
   [-180°, 180°].
2. Four pinhole cameras (640 × 480 px, focal length 500 px), offset by (±0.2, 0) and (0, ±0.2) in x and y with an
   extrinsic translation z = 1, raycast it. Their depth images are turned back into points, merged, and exact
   duplicates removed.
3. 4,000 points are drawn with replacement, so a file repeats about 0.7% of its points.
4. The points are rotated back into the CAD's frame and saved as `<synset>/<model>/<i>.ply` (binary PLY, double
   precision, 96 KB).

**Training, at every load.** `caoa.data.snindoor_dataset.SNIndoorDataset` (a port of ODGNet's `SNAugDataset`) turns
a file into a training input each time it loads it:

1. a crop by a random non-linear surface z = m sin(ax + p) + n cos(by + q) + ux + vy + k, keeping the larger side
   (difficulty "hard", as in `configs/capcm/concat.yaml`: the surface passes through the origin);
2. Gaussian noise, σ 0.005;
3. 4,096 points, a random rotation about the vertical axis, and normalisation.

So every epoch sees a different occlusion and noise of each file. The subset used for training (1/20 of the files,
`data_downscale_factor: 20`, drawn with replacement) is drawn once per run, when the dataset is built.

The notebook can also crop and add noise before saving (`--recipe notebook`): its surface has higher frequencies, a
shift of up to ±0.5 and is applied in the rotated frame, and its noise has σ 0.003. **The SN-Indoor files were not made
that way** (the notebook ran with its commented-out line `final_pcd.points = ...(sampled_points)` active). All 171,992
files have exactly 4,000 points and repeat points, which noise would have removed (statistics below). The default
`--recipe cache` reproduces them.

## The data

| Synset | Name | CADs | Train | Val |
|---|---|---|---|---|
| `02808440` | bathtub | 856 | 600 | 256 |
| `02818832` | bed | 233 | 164 | 69 |
| `02871439` | bookshelf | 452 | 317 | 135 |
| `02933112` | cabinet | 1,571 | 1,100 | 471 |
| `03001627` | chair | 6,778 | 4,745 | 2,033 |
| `04256520` | sofa | 3,173 | 2,222 | 951 |
| `04379243` | table | 8,436 | 5,906 | 2,530 |
| | **total** | **21,499** | **15,054** | **6,445** |

- Files: `<shapenet>-augmented/<synset>/<model>/{0..7}.ply`, 171,992 files, 16 GB, next to `paths.shapenet`.
- Split: per CAD, 70 / 30, from the ShapeNetV2 `splits.json` of the legacy code, restricted to these synsets
  ([`caoa/resources/snindoor_splits.json`](../caoa/resources/snindoor_splits.json)). The loader reads it as
  `<shapenet>/aug_train_test_splits.pkl`: per phase, (mesh, partial) path pairs, in sorted order, under the legacy prefix
  `data/S2CCompletion/ShapeNetV2`, which the loader maps onto `paths.shapenet`. Train has 120,432 pairs and val 51,560.

## Generating it

```bash
uv run --extra snindoor python scripts/build_snindoor.py --workers 8
#   [--seed 0] [--synsets 03001627 ...] [--limit N] [--recipe cache|notebook] [--out DIR] [--split-out FILE] [--overwrite]
```

- Needs ShapeNetCore v2 at `paths.shapenet` and Open3D 0.19.0 (the `snindoor` extra; the version the notebook ran).
- Time: about 0.1 s per sample on one process; about 3 h for the whole set with 8 workers on a 24-thread CPU (measured
  on the 233 bed CADs: 1,864 samples in 107 s). Raycasting is multithreaded, so more workers help less than linearly.
- Every sample has its own seed, from `--seed` and the sample's identity (`sample_seed`), so the files don't depend on
  `--workers` or on the order. Existing files are kept, so an interrupted run resumes; `--overwrite` regenerates them.
- After generating, the script writes the split. If a split file exists and differs, it stops unless `--overwrite`.

The SN-Indoor files behind the released CAPCM were generated in February 2025 without seeds. A new run draws other
rotations, so its files differ from those, with the same statistics (below).

## Verification

Run on 2 Dec 2026 against the notebook itself (its code cell, without the final demo call) and the files on disk.
The original never seeds its random generators, so it was run with `random.seed(s); np.random.seed(s)` before each
sample, `s` being the port's per-sample seed. The cache recipe was run as the notebook with its commented-out line
active. [`tests/snindoor_ref.py`](../tests/snindoor_ref.py) keeps the notebook's code verbatim for the unit tests.

| Check | Result |
|---|---|
| Unit tests (`tests/test_snindoor_generation.py`): mesh reading, both recipes on a synthetic mesh (4 seeds) and on the first CAD of each synset, the crop surface and the crop, resuming | 18 passed |
| 200 random CADs × 8 samples, the notebook's code vs the port, each recipe | 1,600 / 1,600 files byte-identical, each recipe |
| The same, with the notebook's code in a Colab-like environment (Python 3.11, numpy 1.26.4, Open3D 0.19.0, trimesh 4.6.4, from its install log) and the port in this project's (Python 3.12, numpy 2.5.4, Open3D 0.19.0, trimesh 5.1.1) | 1,600 / 1,600 byte-identical, each recipe |
| `build_snindoor.py --workers 8` on all 233 bed CADs × 8, vs the notebook's code | 1,864 / 1,864 byte-identical |
| Split rebuilt from `snindoor_splits.json` vs the existing `aug_train_test_splits.pkl` | equal: all 171,992 pairs, same order |
| The notebook's saved demo outputs (cells 4-7). The crop surface's parameters were recovered from its plotted grid (to 2e-10; the nearest point is 7e-5 from the surface) | the port's crop turns the saved 4,000 points into the saved 3,582, values and order; the saved noise has σ 0.0049-0.0050 (the demo's 0.005) |

Statistics of the files on disk and of the port's, for the same 200 CADs × 8 files (median over files, 5th-95th
percentile; distance from each point to the CAD surface):

| Files | Points | Distinct points | Distance to CAD, median | Distance to CAD, p99 | Extent / CAD extent |
|---|---|---|---|---|---|
| SN-Indoor on disk | 4,000 [4,000-4,000] | 0.993 [0.985-0.996] | 4.7e-4 [5.8e-5-8.9e-4] | 1.3e-3 [7.0e-4-1.6e-3] | 0.997 [0.971-1.000] |
| port, `--recipe cache` | 4,000 [4,000-4,000] | 0.993 [0.985-0.996] | 4.6e-4 [6.3e-5-8.9e-4] | 1.3e-3 [6.5e-4-1.6e-3] | 0.997 [0.972-1.000] |
| port, `--recipe notebook` | 2,758 [2,065-3,841] | 1.000 [1.000-1.000] | 2.0e-3 [1.6e-3-2.1e-3] | 7.6e-3 [6.7e-3-8.1e-3] | 1.002 [0.825-1.027] |
