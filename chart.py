"""Plot actual path components, including startup and release transients."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def traces(folder):
    with (folder/"metrics.csv").open() as f:
        for row in csv.DictReader(f):
            with np.load(folder/f"{row['id']}.npz") as d:
                pose=d["pose"]
            offset=np.unwrap(pose[:,2])-pose[0,2]
            c,s=np.cos(pose[0,2]),np.sin(pose[0,2])
            delta=(pose[:,:2]-pose[0,:2]) @ np.array([[c,-s],[s,c]])
            yield row["axis"],np.column_stack([delta,offset])


def plot(args):
    cfg=json.loads((args.data/"manifest.json").read_text())["config"]
    p,dt=cfg["protocol"],cfg["runner"]["policy_dt"]
    axes=p["axes"]
    baseline=dict(traces(args.base))
    updated=dict(traces(args.data))
    time=np.arange(len(updated[axes[0]]))*dt
    end=p["command_s"]
    ref=p["target"]*np.minimum(time,end)
    colors=["#de7433","#006c72","#536886"]
    plt.rcParams.update({"font.family":args.font,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#ced8de",
                         "text.color":"#172f44","xtick.color":"#4d6170","ytick.color":"#4d6170"})
    fig,plots=plt.subplots(2,2,figsize=(11,7.2),layout=None)
    fig.subplots_adjust(left=.085,right=.974,bottom=.115,top=.795,hspace=.53,wspace=.235)
    fig.text(.061,.931,"S10    低速单轴指令仿真轨迹",fontsize=19,weight="bold")
    fig.text(.061,.873,f"MuJoCo  平地仿真     /     摩擦系数 {p['nominal_mu']}     /     "
             f"输入 {p['target']}     /     {end:g} 秒后指令归零",fontsize=11,color="#536886")
    titles=["X  前进位移（m）","Y  横移位移（m）","Yaw  转角（rad）","横移时的偏航角（°）"]
    for i,(ax,title) in enumerate(zip(plots.ravel(),titles)):
        ax.set_title(title,loc="left",pad=11,fontsize=12)
        ax.grid(axis="y",color="#e2e9ec",lw=.8)
        ax.set_xlim(time[0],time[-1])
        ax.axvspan(end,time[-1],color="#f1f4f6",zorder=-1)
        ax.axvline(end,color="#bdc9d1",lw=1)
        for d,color in zip([baseline,updated],colors):
            y=d[axes[i]][:,i] if i<len(axes) else np.rad2deg(d["Y"][:,-1])
            ax.plot(time,y,color=color,lw=1.8)
        ax.plot(time,ref if i<len(axes) else np.zeros_like(time),color=colors[-1],lw=1.2,ls="--")
        ax.tick_params(length=0,pad=5,labelsize=9)
    handles=[Line2D([],[],color=c,lw=2,ls="--" if c==colors[-1] else "-") for c in colors]
    fig.legend(handles,["原厂","候选","理想轨迹"],loc="upper right",frameon=False,
               bbox_to_anchor=(.985,.972),ncol=len(handles),fontsize=11)
    fig.text(.084,.032,"横轴为指令下发后的秒数，阴影为停车阶段。各图使用起始机身朝向为参考，包含起步和停止瞬间。",fontsize=10,color="#536886")
    fig.savefig(args.out,dpi=args.dpi)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("base","data","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--font",required=True)
    parser.add_argument("--dpi",type=int,required=True)
    plot(parser.parse_args())
