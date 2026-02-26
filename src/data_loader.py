"""Read KITTI scan binaries and indexed 3x4 pose matrices."""
from pathlib import Path
import zipfile
import numpy as np


class KittiSequence:
    """Read scan files from the supplied ZIP or an extracted kitti_sample folder."""

    def __init__(self, path, sequence="00"):
        self.path = Path(path)
        self.archive = None
        self.sequence = sequence
        if self.path.is_file() and self.path.suffix.lower() == ".zip":
            self.archive = zipfile.ZipFile(self.path)
            self.scans = sorted(n for n in self.archive.namelist()
                                if n.endswith(".bin") and Path(n).parent.name in (sequence, "velodyne")
                                and sequence in Path(n).parts)
        elif self.path.is_dir():
            candidates = [self.path / sequence, self.path / "kitti_sample" / sequence,
                          self.path / "sequences" / sequence / "velodyne",
                          self.path / "velodyne", self.path]
            self.scans = []
            for folder in candidates:
                files = sorted(folder.glob("*.bin"))
                if files:
                    self.scans = files
                    break
        else:
            raise FileNotFoundError(f"Dataset not found: {self.path}")
        if len(self.scans) < 2:
            self.close()
            raise ValueError("At least two KITTI .bin scans are required.")
        try:
            self.frame_ids = np.array([int(Path(n).stem) for n in self.scans], dtype=int)
        except ValueError as exc:
            self.close()
            raise ValueError("Scan filenames must contain numeric frame IDs.") from exc
        order = np.argsort(self.frame_ids)
        self.scans = [self.scans[i] for i in order]
        self.frame_ids = self.frame_ids[order]
        if len(np.unique(self.frame_ids)) != len(self.frame_ids):
            self.close()
            raise ValueError("Duplicate frame IDs.")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.archive is not None:
            self.archive.close()

    def scan(self, index):
        entry = self.scans[index]
        raw = self.archive.read(entry) if self.archive is not None else Path(entry).read_bytes()
        if not raw or len(raw) % 16:
            raise ValueError(f"Unexpected KITTI binary size: {entry}")
        a = np.frombuffer(raw, dtype="<f4").reshape(-1, 4)
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite scan data: {entry}")
        return a[:, :3].astype(np.float64)

    def poses(self, override=None):
        """Return full ground-truth camera pose array, indexed by frame ID."""
        if override is not None:
            return load_poses(override)
        if self.archive is not None:
            names = [n for n in self.archive.namelist()
                     if Path(n).name == f"gt_pose_{self.sequence}.txt" or
                     (Path(n).name == f"{self.sequence}.txt" and "poses" in Path(n).parts)]
            if len(names) == 1:
                with self.archive.open(names[0]) as fid:
                    return matrices_from_rows(np.loadtxt(fid, ndmin=2))
        else:
            names = [self.path/f"gt_pose_{self.sequence}.txt",
                     self.path/"kitti_sample"/f"gt_pose_{self.sequence}.txt",
                     self.path.parent/f"gt_pose_{self.sequence}.txt",
                     self.path/"poses"/f"{self.sequence}.txt"]
            for name in names:
                if name.is_file():
                    return load_poses(name)
        return None


def matrices_from_rows(rows):
    if rows.ndim != 2 or rows.shape[1] != 12 or not np.isfinite(rows).all():
        raise ValueError("KITTI poses must have 12 finite values per row.")
    matrices = np.repeat(np.eye(4)[None, :, :], len(rows), axis=0)
    matrices[:, :3, :] = rows.reshape(-1, 3, 4)
    return matrices


def load_poses(path):
    return matrices_from_rows(np.loadtxt(path, ndmin=2))


def load_calibration(path):
    """Tr maps Velodyne coordinates into the rectified left-camera system."""
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        key, sep, values = line.partition(":")
        if sep and key.strip() == "Tr":
            T = matrices_from_rows(np.array([[float(x) for x in values.split()]]))[0]
            R = T[:3, :3]
            if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0:
                raise ValueError("Tr must be a rigid transform.")
            return T
    raise ValueError("Calibration must contain a KITTI Tr: row.")
