"""Voxel-grid preprocessing."""
import numpy as np
import open3d as o3d


def cloud(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Point cloud must contain at least three finite XYZ points.")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


def downsample(points, voxel_size):
    if voxel_size <= 0:
        raise ValueError("Voxel size must be positive.")
    pcd = cloud(points).voxel_down_sample(voxel_size)
    if len(pcd.points) < 3:
        raise ValueError("Too few points after voxel downsampling.")
    return pcd
