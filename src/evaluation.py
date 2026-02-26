"""Frame-aligned planar trajectory evaluation."""
import numpy as np


def ground_truth_xy(camera_poses, frame_ids, Tr=None):
    """Convert camera poses to initial LiDAR frame; fallback is explicitly approximate."""
    frame_ids = np.asarray(frame_ids, dtype=int)
    if len(frame_ids)==0 or frame_ids.min()<0 or frame_ids.max()>=len(camera_poses):
        raise ValueError("Ground truth does not cover the requested frame IDs.")
    cam = camera_poses[frame_ids]
    relative = np.linalg.inv(cam[0]) @ cam
    if Tr is not None:
        lidar = np.linalg.inv(Tr) @ relative @ Tr
        return lidar[:, :2, 3], "calibrated_camera_to_lidar"
    # Camera convention: z forward, x right. Velodyne: x forward, y left.
    # This ignores extrinsic tilt and the camera-LiDAR lever arm.
    return np.column_stack((relative[:, 2, 3], -relative[:, 0, 3])), "approximate_axis_conversion"


def displacement_errors(estimated, reference):
    estimated, reference = np.asarray(estimated), np.asarray(reference)
    if (estimated.shape != reference.shape or estimated.ndim != 2 or
            estimated.shape[1] != 2 or len(estimated)==0 or
            not np.isfinite(estimated).all() or not np.isfinite(reference).all()):
        raise ValueError("Trajectories must be equally sized, finite Nx2 arrays.")
    error = np.linalg.norm(estimated-reference, axis=1)
    return {"fde_m":float(error[-1]),"ade_m":float(error.mean()),
            "rmse_m":float(np.sqrt(np.mean(error**2))),"max_error_m":float(error.max())},error
