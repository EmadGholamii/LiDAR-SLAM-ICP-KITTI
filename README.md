# LiDAR SLAM with ICP on KITTI

Incremental LiDAR point-cloud registration, geometric odometry and 3D mapping using point-to-point Iterative Closest Point (ICP), voxel-grid preprocessing, and the KITTI odometry sequence 00 subset.

This academic 3D Computer Vision project demonstrates SLAM fundamentals. It is an incremental scan-to-map system, not a complete loop-closure SLAM or official KITTI benchmark submission.

![Unified point cloud and estimated path](results/figures/03_global_map.png)

## Features

- Read KITTI Velodyne binary scans directly from ZIP or an extracted directory.
- Sequential point-to-point ICP with a constant-velocity pose prior and registration quality checks.
- Merge all transformed scans into a downsampled global point cloud.
- Evaluate planar trajectory errors using matched frame IDs and optional camera-to-LiDAR calibration.
- Save diagnostic plots, pose matrices, CSV metrics, and a compressed PCD map. Optional Plotly HTML views.

## Quick start

Validated with Python 3.12 and Open3D 0.19.0. Use a virtual environment from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline --demo --output results/runs/demo
python -m pytest -q
```

The original synthetic demo generates a 12-frame static scene with known motion and calibration. Its smaller 0.15 m default voxel size differs from the KITTI run's 0.5 m. No external data are required for the demo or tests.

## Reproduce the KITTI experiment

Place the supplied dataset at `data/kitti_sample.zip` (see [data instructions](data/README.md)). Run:

```bash
python -m src.pipeline --dataset data/kitti_sample.zip --output results/runs/kitti
```

Append `--html` for interactive 3D Plotly figures (the HTML references Plotly's CDN). For the exact camera/LiDAR transformation, supply the matching official extrinsic calibration:

```bash
python -m src.pipeline --dataset data/kitti_sample.zip --calibration data/calib.txt --output results/runs/calibrated
```

The attached dataset has no calibration file. The delivered KITTI result therefore uses an **approximate axis-only** reference conversion; it is not a calibrated benchmark error. The dataset itself is not included in the repository. No fake calibration is substituted for KITTI.

Open the corrected notebook with `jupyter notebook notebooks/lidar_slam.ipynb`.

## Results on the supplied 142-frame subset

| Quantity | Historical notebook | Corrected run |
| --- | ---: | ---: |
| Input scans | 142 | 142 |
| Voxel size | 0.5 m | 0.5 m |
| Map points | Not recorded | 48,662 |
| Mean ICP fitness | Not recorded | 0.9975 |
| Mean inlier ICP RMSE | Not recorded | 0.2415 m |
| Final displacement error (FDE) | 0.7509 m | 0.7340 m |
| Average displacement error (ADE) | 0.8130 m | 0.7708 m |
| Registration and loading time | Not recorded | 19.3 s |

The recorded errors are **approximate planar comparisons** because the exact KITTI sensor extrinsic was missing. The historical evaluation also misindexed frame 5 as frame 1. The updated evaluation aligns true frame IDs, changes initialization to the consecutive pair 0 and 1, and rejects poor registrations. These figures are not a claim of official benchmark performance or necessarily a fair numerical comparison. Runtime depends on hardware; reproduction may vary slightly across builds.

![Estimated trajectory and approximate ground truth](results/figures/04_trajectory.png)

The complete run processed every supplied frame in chronological order. See [metrics](results/metrics.json), [trajectory](results/trajectory.csv), [registration diagnostics](results/registration_diagnostics.csv) and [results index](results/README.md). Historical values and plots are retained independently.

## Repository structure

| Path | Content |
| --- | --- |
| `src/` | Data loading, voxel preprocessing, registration, mapping, evaluation, visualization, CLI, synthetic demo |
| `notebooks/` | Corrected runnable walkthrough and archived original experiment |
| `data/` | Data and calibration instructions |
| `results/` | Reproduced KITTI outputs, metrics, historical evidence and derived visualizations |
| `docs/` | Methodology and limitations |
| `tests/` | Unit and end-to-end checks |

For equations, pose conventions, original issues, and limitations, see [methodology](docs/methodology.md).

**Data attribution:** KITTI Vision Benchmark / Odometry, Geiger, Lenz and Urtasun. Original data are deliberately excluded; respect the dataset's terms before publishing derived results. The university assignment document and student identifiers are excluded.
