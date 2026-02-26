"""Run chronological ICP mapping and save reproducible results."""
import os
os.environ.setdefault("OMP_NUM_THREADS","2")
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import open3d as o3d
from .data_loader import KittiSequence,load_calibration
from .mapping import build_map
from .evaluation import ground_truth_xy, displacement_errors
from .visualization import plot_pair,plot_map,plot_trajectory,plot_diagnostics,interactive_views
from .sample import create_demo


def run(dataset, output, frame_count=None, calibration=None, ground_truth=None, sequence="00",
        voxel_size=.5, threshold=2., max_iterations=100,min_fitness=.25,max_rmse=1.0,
        html=False, label="KITTI input", progress=print):
    output=Path(output);figures=output/"figures";figures.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    with KittiSequence(dataset,sequence) as data:
        ids,poses,pcd,diagnostics,pair=build_map(data,count=frame_count,voxel_size=voxel_size,
               threshold=threshold,max_iterations=max_iterations,min_fitness=min_fitness,max_rmse=max_rmse,
               progress=progress)
        reference_poses=data.poses(ground_truth)
    registration_s=time.perf_counter()-start
    estimated=poses[:,:2,3]
    reference=None;error=None;mode="not_evaluated";errors=None
    if reference_poses is not None:
        Tr=load_calibration(calibration) if calibration is not None else None
        reference,mode=ground_truth_xy(reference_poses,ids,Tr)
        errors,error=displacement_errors(estimated,reference)
    elif calibration is not None:
        raise ValueError("Calibration was supplied but ground truth is unavailable.")
    np.savetxt(output/"estimated_lidar_poses.txt",poses[:,:3,:].reshape(len(ids),12),fmt="%.9e")
    with (output/"trajectory.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["frame_id","est_x_m","est_y_m","gt_x_m","gt_y_m","error_m"])
        for j,i in enumerate(ids):
            row=[int(i),*estimated[j]]
            row+=([*reference[j],error[j]] if reference is not None else ["","",""])
            writer.writerow(row)
    with (output/"registration_diagnostics.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(diagnostics[0]));writer.writeheader();writer.writerows(diagnostics)
    if not o3d.io.write_point_cloud(str(output/"final_unified_map.pcd"),pcd,write_ascii=False,compressed=True):
        raise OSError("Unable to export unified map.")
    target,source,transform=pair
    plot_pair(target,source,transform,figures)
    plot_map(pcd,poses,figures)
    plot_trajectory(ids,estimated,reference,error,mode,figures)
    plot_diagnostics(diagnostics,figures)
    if html:
        interactive_views(target,source,transform,pcd,output)
    metrics={
        "dataset":label,"sequence":sequence,"frame_count":len(ids),"first_frame_id":int(ids[0]),
        "last_frame_id":int(ids[-1]),"map_points":len(pcd.points),
        "parameters":{"voxel_size_m":voxel_size,"max_correspondence_distance_m":threshold,
                      "max_iterations_per_frame":max_iterations,"min_fitness":min_fitness,"max_inlier_rmse_m":max_rmse},
        "initial_pair":{"target_frame":int(ids[0]),"source_frame":int(ids[1]),
                        "source_to_target_transform":transform.tolist(),"fitness":diagnostics[1]["fitness"],
                        "rmse_m":diagnostics[1]["inlier_rmse_m"]},
        "registration":{"mean_fitness":float(np.mean([r["fitness"] for r in diagnostics[1:]])),
                        "mean_inlier_rmse_m":float(np.mean([r["inlier_rmse_m"] for r in diagnostics[1:]])),
                        "min_fitness":float(np.min([r["fitness"] for r in diagnostics[1:]])),
                        "registration_and_loading_seconds":registration_s},
        "trajectory_evaluation":{"coordinate_mode":mode,"calibration_supplied":calibration is not None,
                                 "metrics":errors,
                                 "note":"Approximate axis-only comparison is not calibrated benchmark accuracy."
                                         if mode=="approximate_axis_conversion" else
                                         "Planar error for this input sequence; no trajectory fitting."},
        "total_seconds":time.perf_counter()-start,"open3d_version":o3d.__version__,"numpy_version":np.__version__
    }
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    if progress is not None:progress(json.dumps(metrics,indent=2))
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset",type=Path,help="Path to kitti_sample.zip or extracted folder")
    source.add_argument("--demo",action="store_true",help="Generate a small original synthetic scene")
    parser.add_argument("--output",type=Path,default=Path("results/runs/latest"))
    parser.add_argument("--frames",type=int)
    parser.add_argument("--sequence",default="00")
    parser.add_argument("--calibration",type=Path,help="KITTI sequence calibration containing Tr")
    parser.add_argument("--ground-truth",type=Path,help="Optional external KITTI pose file")
    parser.add_argument("--voxel-size",type=float,help="Voxel size in meters (KITTI 0.5; synthetic demo 0.15)")
    parser.add_argument("--threshold",type=float,default=2.)
    parser.add_argument("--max-iterations",type=int,default=100)
    parser.add_argument("--min-fitness",type=float,default=.25)
    parser.add_argument("--max-rmse",type=float,default=1.)
    parser.add_argument("--html",action="store_true")
    args=parser.parse_args()
    dataset=create_demo(args.output/"synthetic_input") if args.demo else args.dataset
    calibration=dataset/"calib.txt" if args.demo else args.calibration
    voxel_size = args.voxel_size if args.voxel_size is not None else (.15 if args.demo else .5)
    run(dataset,args.output,args.frames,calibration,args.ground_truth,args.sequence,voxel_size,
        args.threshold,args.max_iterations,args.min_fitness,args.max_rmse,args.html,
        "original synthetic demonstration" if args.demo else "KITTI supplied sequence")


if __name__=="__main__":
    main()
