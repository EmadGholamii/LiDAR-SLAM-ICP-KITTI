import os
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
import pytest
from src.data_loader import KittiSequence, matrices_from_rows, load_calibration
from src.evaluation import ground_truth_xy, displacement_errors
from src.preprocessing import downsample
from src.registration import is_rigid, register
from src.sample import create_demo
from src.pipeline import run


def test_pose_shape():
    a=matrices_from_rows(np.eye(4)[:3,:].reshape(1,12))
    assert np.allclose(a[0],np.eye(4))
    with pytest.raises(ValueError):
        matrices_from_rows(np.zeros((3,11)))


def test_errors():
    E=np.array([[0,0],[3,4],[0,2]])
    G=np.zeros_like(E)
    m,e=displacement_errors(E,G)
    assert m["fde_m"]==2
    assert np.isclose(m["ade_m"],7/3)
    with pytest.raises(ValueError):
        displacement_errors(E,G[:-1])


def test_exact_calibration_and_frame_alignment(tmp_path):
    root=create_demo(tmp_path/"data",count=4)
    with KittiSequence(root) as seq:
        gt=seq.poses()
        assert list(seq.frame_ids)==[0,1,2,3]
        assert seq.scan(0).shape[1]==3
    Tr=load_calibration(root/"calib.txt")
    xy,mode=ground_truth_xy(gt,[0,2,3],Tr)
    assert mode=="calibrated_camera_to_lidar"
    np.testing.assert_allclose(xy,[[0,0],[1,.06],[1.5,.135]],atol=1e-8)
    approx,mode=ground_truth_xy(gt,[0,2,3])
    assert mode=="approximate_axis_conversion"
    np.testing.assert_allclose(approx,xy,atol=1e-8)
    with pytest.raises(ValueError):
        ground_truth_xy(gt,[0,4],Tr)


def test_rigid_transform_and_registration():
    rng=np.random.default_rng(42)
    xyz=rng.uniform(-2,2,(700,3))
    offset=np.array([.15,-.08,.04])
    target=downsample(xyz,.05);source=downsample(xyz-offset,.05)
    reg=register(source,target,threshold=.4,max_iterations=80,min_fitness=.8,max_rmse=.05)
    assert is_rigid(reg.transform)
    assert np.allclose(reg.transform[:3,3],offset,atol=.01)
    assert reg.fitness>.95
    assert not is_rigid(np.zeros((4,4)))


def test_bad_scan_format(tmp_path):
    (tmp_path/"000000.bin").write_bytes(b"bad")
    np.zeros((4,4),dtype="<f4").tofile(tmp_path/"000001.bin")
    with KittiSequence(tmp_path) as seq:
        with pytest.raises(ValueError,match="binary size"):
            seq.scan(0)


def test_reject_low_quality_icp():
    rng=np.random.default_rng(52)
    xyz=rng.uniform(-2,2,(400,3))
    with pytest.raises(RuntimeError,match="Rejected registration"):
        register(downsample(xyz+100,.05),downsample(xyz,.05),threshold=.2)


def test_frame_gap_stops_mapping(tmp_path):
    from src.mapping import build_map
    root=create_demo(tmp_path/"demo",count=3)
    (root/"00"/"000001.bin").rename(root/"00"/"000005.bin")
    with KittiSequence(root) as seq:
        with pytest.raises(ValueError,match="consecutive"):
            build_map(seq)


def test_end_to_end_demo(tmp_path):
    data=create_demo(tmp_path/"data",count=5)
    out=tmp_path/"results"
    m=run(data,out,calibration=data/"calib.txt",label="synthetic test",progress=None,voxel_size=.15)
    assert m["frame_count"]==5
    assert m["map_points"]>1000
    assert m["trajectory_evaluation"]["coordinate_mode"]=="calibrated_camera_to_lidar"
    assert m["trajectory_evaluation"]["metrics"]["ade_m"]<.1
    assert (out/"final_unified_map.pcd").stat().st_size>100
    assert (out/"trajectory.csv").exists()
    assert len(list((out/"figures").glob("*.png")))==6
