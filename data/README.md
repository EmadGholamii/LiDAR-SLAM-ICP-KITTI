# Input data

## KITTI odometry sequence 00

This project was originally developed on the supplied subset of the [KITTI Vision Benchmark / Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php). The supplied archive contains 142 consecutive Velodyne scans (IDs 000000 through 000141) and the full sequence 00 camera ground-truth poses (4,541 rows). Each scan contains little-endian float32 records `[x, y, z, reflectance]` in meters. All 142 files were validated: 17,200,381 points, no nonfinite values.

Raw dataset files are omitted from this public-project package. Use your previously supplied archive unchanged, place it at `data/kitti_sample.zip`, and run directly (no extraction is necessary):

```bash
python -m src.pipeline --dataset data/kitti_sample.zip --output results/runs/kitti
```

Alternatively place the extracted contents in `data/kitti_sample/`:

```text
data/kitti_sample/
    00/
        000000.bin
        ...
        000141.bin
    gt_pose_00.txt
    readme.txt
```

To reconstruct this subset independently, obtain sequence 00 Velodyne point clouds and ground-truth poses through the official KITTI site. Use the first 142 scans and the original full pose file. If you have the full sequence, select `--frames 142`. The code also accepts a standard extracted KITTI directory with `sequences/00/velodyne/` and `poses/00.txt`.

## Calibration

The provided archive lacks `calib.txt` and timestamps. The pose file describes rectified left-camera coordinates; the scan points use Velodyne coordinates. Without the matching official extrinsic `Tr`, the code reports a clearly labeled approximate axis-only comparison (camera Z forward, negative camera X left). To compute a calibrated planar comparison, obtain the matching sequence 00 calibration from KITTI and supply it explicitly:

```bash
python -m src.pipeline --dataset data/kitti_sample.zip --calibration data/calib.txt --output results/runs/calibrated
```

The optional `--ground-truth` argument supplies an external KITTI 12-column pose file if not present in the input. Without ground truth the mapping still runs, but no displacement metrics are fabricated. All data and calibration must correspond to the same sequence, frame IDs and sensor conventions.

The project also provides an original procedural demo with known poses and exact synthetic calibration. It is not KITTI data; its finer 0.15 m default voxel size suits the smaller sample scene:

```bash
python -m src.pipeline --demo --output results/runs/demo
```

Follow KITTI's dataset terms and attribution requirements before redistributing any input or derived files.
