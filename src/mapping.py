"""Incremental scan-to-map registration in strictly chronological order."""
import copy
import time
import numpy as np
from .preprocessing import downsample
from .registration import register


def build_map(sequence, count=None, voxel_size=0.5, threshold=2.0, max_iterations=100,
              min_fitness=0.25, max_rmse=1.0, progress=None):
    """Return pose for every frame ID, downsampled map, diagnostics and initial pair."""
    count = len(sequence.scans) if count is None else count
    if not 2 <= count <= len(sequence.scans):
        raise ValueError("Frame count must be between 2 and the available scan count.")
    ids = sequence.frame_ids[:count]
    if not np.all(np.diff(ids) == 1):
        raise ValueError("This constant-velocity pipeline requires consecutive frame IDs.")
    base = downsample(sequence.scan(0), voxel_size)
    global_map = copy.deepcopy(base)
    poses = [np.eye(4)]
    diagnostics = [{"frame_id":int(ids[0]),"fitness":None,"inlier_rmse_m":None,
                    "correspondences":None,"runtime_s":0.0,"map_points":len(global_map.points)}]
    first_pair = None
    for i in range(1,count):
        start = time.perf_counter()
        current = downsample(sequence.scan(i), voxel_size)
        if i == 1:
            guess = poses[-1].copy()
        else:
            relative = np.linalg.inv(poses[-2]) @ poses[-1]
            guess = poses[-1] @ relative
        try:
            result = register(current, global_map, guess, threshold, max_iterations, min_fitness, max_rmse)
        except RuntimeError as err:
            raise RuntimeError(f"Frame {ids[i]:06d}: {err}. Mapping stopped before merging.") from err
        if i == 1:
            first_pair = (copy.deepcopy(base),copy.deepcopy(current),result.transform.copy())
        poses.append(result.transform)
        aligned = copy.deepcopy(current).transform(result.transform)
        global_map = (global_map + aligned).voxel_down_sample(voxel_size)
        diagnostic = {"frame_id":int(ids[i]),"fitness":result.fitness,
                      "inlier_rmse_m":result.rmse,"correspondences":result.correspondence_count,
                      "runtime_s":time.perf_counter()-start,"map_points":len(global_map.points)}
        diagnostics.append(diagnostic)
        if progress is not None and (i % 10 == 0 or i == count-1):
            progress(f"Processed {i+1}/{count} frames; map points={len(global_map.points):,}; "
                     f"fitness={result.fitness:.3f}; RMSE={result.rmse:.3f} m")
    return ids, np.stack(poses), global_map, diagnostics, first_pair
