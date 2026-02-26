"""Point-to-point ICP and explicit registration quality checks."""
from dataclasses import dataclass
import numpy as np
import open3d as o3d


@dataclass
class Registration:
    transform: np.ndarray
    fitness: float
    rmse: float
    correspondence_count: int


def is_rigid(T):
    if T.shape != (4,4) or not np.isfinite(T).all():
        return False
    R = T[:3,:3]
    return (np.allclose(T[3], [0,0,0,1], atol=1e-7)
            and np.allclose(R.T @ R, np.eye(3), atol=1e-5)
            and np.isclose(np.linalg.det(R), 1.0, atol=1e-5))


def register(source, target, initial=None, threshold=2.0, max_iterations=100,
             min_fitness=0.25, max_rmse=1.0):
    """Estimate source-local to target coordinates; fail on poor fit."""
    if threshold <= 0 or max_iterations < 1 or not 0 <= min_fitness <= 1 or max_rmse <= 0:
        raise ValueError("Invalid ICP parameters.")
    initial = np.eye(4) if initial is None else np.asarray(initial)
    if not is_rigid(initial) or len(source.points)<3 or len(target.points)<3:
        raise ValueError("ICP requires finite rigid initialization and nonempty point sets.")
    result = o3d.pipelines.registration.registration_icp(
        source, target, threshold, initial,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations,
                                                          relative_fitness=1e-6,
                                                          relative_rmse=1e-6))
    T = result.transformation
    count = len(result.correspondence_set)
    if (not is_rigid(T) or count < 3 or not np.isfinite(result.inlier_rmse)
            or result.fitness < min_fitness or result.inlier_rmse > max_rmse):
        raise RuntimeError(f"Rejected registration: fitness={result.fitness:.4f}, "
                           f"inlier RMSE={result.inlier_rmse:.4f} m, correspondences={count}")
    return Registration(T.copy(), float(result.fitness), float(result.inlier_rmse), count)
