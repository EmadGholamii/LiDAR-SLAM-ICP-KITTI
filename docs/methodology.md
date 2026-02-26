# Methodology

## Geometry and pipeline

- **Input:** KITTI sequence 00, 142 consecutive Velodyne scans, coordinates in meters. Read float32 records as four columns; use XYZ for geometry and omit reflectance. Validate binary sizes, frame IDs and finite values.
- **Preprocessing:** 0.5 m voxel-grid downsampling reduces input and global-map density. No learned component or camera imagery is necessary.
- **Initial pair:** register consecutive frames 0 and 1 (within the assignment's ten-frame limit) with point-to-point ICP, identity initialization and a maximum 2 m correspondence distance. Visualize each pair before and after registration. The original demonstration used frames 0 and 5, but that pair cannot be treated as poses of frames 0 and 1.
- **Incremental mapping:** pose T_i maps frame-i LiDAR coordinates to the initial LiDAR frame. Start with T_0 = I. At each subsequent frame, the target is the current global map. For i >= 2, the constant-velocity prior is T_guess = T_(i-1) [inv(T_(i-2)) T_(i-1)]. Open3D's point-to-point ICP updates T_guess through nearest-neighbor correspondence and least-squares rigid alignment. The result is already a global pose; do not apply the previous transform a second time.
- **Acceptance:** reject nonrigid or nonfinite transforms, fewer than three correspondences, fitness below 0.25, or inlier RMSE above 1 m by default. These are configurable heuristic quality thresholds, not guarantees of correctness. A rejected frame stops the run before merging, rather than silently adding a bad pose or claiming successful localization. Open3D exposes fitness/RMSE, not a proof of convergence; a nonzero fitness alone is not convergence. Use 100 maximum iterations and explicit relative fitness/RMSE tolerances. Transform the accepted scan, merge and voxel-downsample the map.
- **Output:** one pose per frame, trajectory CSV, registration diagnostics, a compressed PCD map, before/after comparison, map/trajectory/error plots and optional interactive Plotly views.

## Trajectory evaluation

KITTI's pose file has an ordered 3x4 camera-to-initial-camera transform per frame. Select rows by numeric scan ID, not merely by array length. Normalize to the first selected camera pose. If Tr is the rigid LiDAR-to-rectified-camera transform, compute

```text
T_camera_relative_i = inv(T_camera_start) @ T_camera_i
T_lidar_relative_i = inv(Tr) @ T_camera_relative_i @ Tr
```

Compare estimated and reference LiDAR world X,Y translations. In the actual provided archive the sequence calibration is missing. Therefore the axis correspondence (camera Z, negative camera X) is used only as a transparent approximation, excluding extrinsic tilt and the camera-LiDAR lever arm. A calibrated comparison can be produced using the matching official Tr. There is no trajectory fitting or post-hoc rotation to minimize error.

For a matched planar estimate p_i and reference q_i, FDE = ||p_last - q_last|| and ADE = mean_i ||p_i - q_i||. The pipeline computes both and optionally RMSE and maximum displacement. When the ground truth is unavailable, no errors are calculated.

## Issues in the historical notebook and report

The original experiment selected frame 5 against frame 0, then populated global_poses with the poses of 0 and 5 as if they were consecutive indices, and iterated from frame 2. Thus frame 1 was absent, frame 5 was duplicated, and the initial relative motion represented five frame intervals rather than one. Its path metrics were consequently not a fully aligned per-frame evaluation. The report's FDE (0.7502 m) also differs from the notebook's FDE (0.7509 m). Both historical ADE values are 0.8130 m. The original notebook used an axis-only camera/LiDAR approximation and substituted zero reference coordinates on an exception; this could invalidate the comparison. The revised implementation keeps historical values separate, matches frame IDs, uses strictly ordered scans, checks ICP quality, supports exact extrinsics, and does not fabricate reference data.

Original notebook and plots are retained for provenance (large interactive output payloads removed); the legacy notebook is not the recommended runnable implementation.

## Limitations

This is incremental geometric LiDAR odometry and mapping, illustrating SLAM fundamentals, **not** a full loop-closing SLAM system. There is no loop closure, pose graph, motion compensation beyond the original KITTI preprocessed scans, or dynamic object rejection. ICP may drift or fail in low-overlap regions, repetitive structures and moving traffic. Voxel-grid size and correspondence threshold trade accuracy for runtime. Metrics on a 142-frame subset do not establish full-benchmark performance. An approximate evaluation is not suitable for benchmark submission.

## References

- KITTI Vision Benchmark, Odometry: https://www.cvlibs.net/datasets/kitti/eval_odometry.php
- Geiger, Lenz and Urtasun, *Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite*, CVPR 2012.
- Besl and McKay, *A Method for Registration of 3-D Shapes*, IEEE TPAMI, 1992.
- Open3D: https://www.open3d.org/
