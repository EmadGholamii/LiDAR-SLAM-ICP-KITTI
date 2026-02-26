"""Generate a small original synthetic LiDAR-style sequence for portable testing."""
from pathlib import Path
import numpy as np


def create_demo(directory, count=12, seed=24):
    directory=Path(directory)
    scans=directory/"00"
    scans.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    # A non-planar static scene: floor, side walls, and distributed structures.
    floor=np.column_stack((rng.uniform(-8,24,28000),rng.uniform(-9,9,28000),
                           rng.normal(-1.6,.02,28000)))
    wall1=np.column_stack((rng.uniform(-6,23,7000),rng.normal(-7,.025,7000),rng.uniform(-1.6,4,7000)))
    wall2=np.column_stack((rng.uniform(-6,23,7000),rng.normal(7,.025,7000),rng.uniform(-1.6,4,7000)))
    objects=[]
    for x,y in [(-2,-3),(4,3),(8,-4),(13,2),(18,-3)]:
        objects.append(np.column_stack((rng.uniform(x-1,x+1,2500),rng.uniform(y-.8,y+.8,2500),
                                        rng.uniform(-1.6,3,2500))))
    points=np.concatenate([floor,wall1,wall2,*objects])
    poses=[]
    for i in range(count):
        theta=.006*i
        c,s=np.cos(theta),np.sin(theta)
        R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        t=np.array([.50*i,.015*i**2,0.0])
        T=np.eye(4);T[:3,:3]=R;T[:3,3]=t
        poses.append(T)
        local=(points-t) @ R
        local=local[np.linalg.norm(local,axis=1)<18]
        local=local+rng.normal(0,.007,local.shape)
        raw=np.column_stack((local,np.ones(len(local)))).astype("<f4")
        raw.tofile(scans/f"{i:06d}.bin")
    # This rigid, idealized coordinate transform is exact only for the synthetic scene.
    Tr=np.array([[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]],dtype=float)
    camera=[Tr @ pose @ np.linalg.inv(Tr) for pose in poses]
    np.savetxt(directory/"gt_pose_00.txt",np.asarray(camera)[:,:3,:].reshape(count,12))
    (directory/"calib.txt").write_text("Tr: "+" ".join(map(str,Tr[:3,:].ravel()))+"\n",encoding="ascii")
    (directory/"README.txt").write_text("Original procedural static-scene demo; not KITTI data.\n",encoding="ascii")
    return directory
