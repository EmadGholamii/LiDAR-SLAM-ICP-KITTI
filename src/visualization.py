"""Diagnostic 2D and 3D figures; optional interactive Plotly exports."""
import copy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def _save(fig, path):
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _sample(pcd, max_points, seed=24):
    points=np.asarray(pcd.points)
    if len(points)>max_points:
        ids=np.random.default_rng(seed).choice(len(points),max_points,replace=False)
        return points[ids]
    return points


def plot_pair(target, source, transform, output):
    a=_sample(target,30000)
    b=_sample(source,30000)
    aligned=b @ transform[:3,:3].T + transform[:3,3]
    for points,label,name in [(b,"Before ICP","01_unregistered.png"),(aligned,"After ICP","02_registered.png")]:
        fig=plt.figure(figsize=(12,5.5),layout="constrained")
        ax=fig.add_subplot(121,projection="3d")
        ax.scatter(*a.T,s=.6,c="#2067a5",alpha=.55,label="Target")
        ax.scatter(*points.T,s=.6,c="#e05243",alpha=.55,label="Source")
        ax.set(xlabel="X forward (m)",ylabel="Y left (m)",zlabel="Z (m)",title=f"{label} | 3D")
        ax.view_init(elev=27,azim=-65)
        ax.set_box_aspect((1,1,.35))
        ax.zaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=9)
        ax=fig.add_subplot(122)
        ax.scatter(a[:,0],a[:,1],s=.7,c="#2067a5",alpha=.55,label="Target")
        ax.scatter(points[:,0],points[:,1],s=.7,c="#e05243",alpha=.55,label="Source")
        ax.set(xlabel="X forward (m)",ylabel="Y left (m)",title=f"{label} | top-down view")
        ax.axis("equal")
        ax.legend(loc="upper right",markerscale=5)
        _save(fig,output/name)


def plot_map(pcd, poses, output):
    p=_sample(pcd,100000)
    x,y,z=p.T
    fig=plt.figure(figsize=(14,6))
    fig.subplots_adjust(left=.035,right=.91,bottom=.12,top=.90,wspace=.31)
    a=fig.add_subplot(121,projection="3d")
    colors=a.scatter(x,y,z,c=np.clip(z,-4,8),cmap="viridis",s=.7,alpha=.8)
    a.plot(*poses[:,:3,3].T,color="#e35b3d",lw=2,label="Estimated path")
    a.set(xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)",title="Incremental LiDAR map")
    aspect=np.maximum(np.ptp(p,axis=0),1e-6)
    aspect[2]=max(aspect[2],.32*max(aspect[:2]))
    a.set_box_aspect(aspect)
    a.zaxis.set_major_locator(MaxNLocator(4))
    a.tick_params(labelsize=9)
    a.set_title("Incremental LiDAR map (vertical scale exaggerated)")
    a.view_init(elev=31,azim=-72)
    b=fig.add_subplot(122)
    b.scatter(x,y,c=np.clip(z,-4,8),cmap="viridis",s=.65,alpha=.8)
    b.plot(*poses[:,:2,3].T,color="#e35b3d",lw=1.6,label="Estimated path")
    b.set(xlabel="X forward (m)",ylabel="Y left (m)",title="Top-down view")
    b.axis("equal")
    b.legend(loc="best")
    fig.colorbar(colors,cax=fig.add_axes([.94,.26,.013,.46]),label="Height Z (m), clipped colors")
    _save(fig,output/"03_global_map.png")


def plot_trajectory(ids, estimated, reference, error, mode, output):
    fig,ax=plt.subplots(figsize=(8,5.5),layout="constrained")
    ax.plot(*estimated.T,label="Estimated ICP",color="#dc5b3e",lw=2)
    if reference is not None:
        ax.plot(*reference.T,label="Ground truth",color="#1679a0",lw=1.7,ls="--")
    ax.scatter(*estimated[0],s=35,c="#252525",label="Start",zorder=4)
    ax.set(title="Planar trajectory"+(" (approximate axis conversion)" if mode=="approximate_axis_conversion" else ""),
           xlabel="X forward (m)",ylabel="Y left (m)")
    ax.axis("equal")
    ax.grid(alpha=.22)
    ax.legend()
    _save(fig,output/"04_trajectory.png")
    if error is not None:
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        ax.plot(ids,error,color="#2067a5")
        ax.axhline(error.mean(),color="#dc5b3e",ls="--",label=f"ADE = {error.mean():.3f} m")
        ax.set(title="Frame-aligned planar displacement error",xlabel="Frame ID",ylabel="Error (m)")
        ax.grid(alpha=.22);ax.legend()
        _save(fig,output/"05_displacement_error.png")


def plot_diagnostics(diagnostics,output):
    rows=diagnostics[1:]
    ids=[r["frame_id"] for r in rows]
    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True,layout="constrained")
    for ax,key,label,color in zip(axes,["fitness","inlier_rmse_m","map_points"],
            ["ICP fitness","Inlier RMSE (m)","Map points"],["#2067a5","#dc5b3e","#238b72"]):
        ax.plot(ids,[r[key] for r in rows],color=color)
        ax.set_ylabel(label);ax.grid(alpha=.22)
    axes[-1].set_xlabel("Frame ID")
    fig.suptitle("Registration diagnostics and map growth")
    _save(fig,output/"06_diagnostics.png")


def interactive_views(target,source,transform,pcd,output):
    import plotly.graph_objects as go
    a=_sample(target,30000);b=_sample(source,30000)
    aligned=b @ transform[:3,:3].T + transform[:3,3]
    for p,name in [(b,"unregistered"),(aligned,"registered")]:
        fig=go.Figure()
        for points,label,color in [(a,"Target","#2067a5"),(p,"Source","#e05243")]:
            fig.add_trace(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],
                    mode="markers",marker=dict(size=1.5,color=color,opacity=.6),name=label))
        fig.update_layout(title=f"ICP: {name}",scene=dict(aspectmode="data"))
        fig.write_html(output/f"{name}.html",include_plotlyjs="cdn")
    p=_sample(pcd,80000)
    fig=go.Figure(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode="markers",
                  marker=dict(size=1.5,color=p[:,2],colorscale="Viridis",colorbar=dict(title="Z (m)"))))
    fig.update_layout(title="Unified 3D LiDAR map",scene=dict(aspectmode="data"))
    fig.write_html(output/"global_map.html",include_plotlyjs="cdn")
