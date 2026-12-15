"""Plot paired S10 displacements and two contact/transition checks from saved CSV runs."""
import argparse
import csv
import math
from pathlib import Path
import tomllib

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np


def read(path):
    return tomllib.loads(path.read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def setup(d):
    plt.rcParams.update({"font.family":d["font"], "text.color":d["ink"],
        "axes.labelcolor":d["muted"], "axes.edgecolor":d["grid"],
        "xtick.color":d["muted"], "ytick.color":d["muted"],
        "axes.spines.top":False, "axes.spines.right":False,
        "axes.spines.left":False, "axes.unicode_minus":True, "font.size":12,
        "xtick.major.size":0,"ytick.major.size":0,"axes.axisbelow":True})


def heading(fig,d,title,sub):
    fig.text(.05,.91,title,weight="bold",fontsize=21)
    fig.text(.05,.84,sub,color=d["muted"],fontsize=12)


def plot_match(args,cfg,d):
    p = cfg["protocol"]
    study = read(args.study)["stress"]
    tests = rows(args.data)
    n, axes = study["trials"], p["axes"]
    by_key = {(r["policy"],int(r["id"]),r["axis"]):r for r in tests}
    assert len(by_key)==len(tests)==len(d["policies"])*n*len(axes)
    for i in range(n):
        for key in ("command","mu","mass_ratio","com_shift_y","kd_ratio","delay"):
            assert len({by_key[name,i,axis][key] for name in d["policies"] for axis in axes})==1
    assert all(float(r["command"])==p["target"] for r in tests)
    displacements = d["displacements"]
    target = p["target"]*p["command_s"]
    units = {"centimeter":100, "degree":math.degrees(1)}
    factors = [units[k] for k in d["scale"]]
    fig = plt.figure(figsize=(11,6.2))
    heading(fig,d,f"原厂与 {d['names'][-1]}   /   {p['command_s']:g} 秒内能走多远、转多少度",
            f"山猫 S10   ·   MuJoCo 仿真   ·   {n} 组相同条件   ·   每组分别测试前进、横移和转向")
    ax = fig.add_axes([.295,.185,.50,.565])
    ax.set_xlim(-.13,1.14)
    ax.set_ylim(-.5,len(axes)-.5)
    ax.set_yticks([])
    ax.set_xticks(np.linspace(0,1,5))
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    ax.tick_params(pad=8,labelsize=11)
    ax.grid(axis="x",color=d["grid"])
    ax.axvline(0,color=d["muted"],lw=1)
    ax.axvline(1,color=d["muted"],ls="--",lw=1.5)
    ax.text(1.14,1.03,"平均净响应",ha="center",color=d["muted"],fontsize=11,transform=ax.transAxes)
    for i,axis in enumerate(axes):
        y = len(axes)-i-1
        unit = d["units"][i]
        factor = factors[i]
        ax.text(-.73,y+.10,d["labels"][i],va="center",fontsize=16,weight="bold")
        ax.text(-.73,y-.16,f"目标 {factor*target:.2f} {unit}",va="center",fontsize=11,color=d["muted"])
        for j,policy in enumerate(d["policies"]):
            yy = y + (.16 if j==0 else -.16)
            numbers = np.array([float(by_key[policy,k,axis][displacements[i]]) for k in range(n)])
            value = numbers.mean()
            ratio = value/target
            col=d["palette"][j]
            ax.text(-.22,yy,d["names"][j],ha="right",va="center",fontsize=13,weight="bold",color=col)
            ax.barh(yy,ratio,height=.17,color=col)
            ax.scatter([ratio],[yy],s=26,color=col,zorder=4)
            ax.text(1.35,yy,f"{factor*value:.2f} {unit}".replace("-","−"),ha="right",
                    va="center",fontsize=15,weight="bold",color=col)
        if y:
            ax.axhline(y-.5,xmin=-.49,xmax=1.2,color=d["grid"],lw=1,clip_on=False)
    fig.text(.05,.045,"条形长度表示平均净响应占目标的比例。虚线为理想目标，零线左侧表示运动方向相反。",
             color=d["muted"],fontsize=11)
    fig.savefig(args.out/"paired.png",dpi=d["dpi"])
    plt.close(fig)


def plot_review(args,cfg,d,r):
    p=cfg["protocol"]
    protocol=read(args.sequence)["cycle"]
    seq=protocol["commands"]
    ix=r["index"]
    lat=p["axes"].index(r["axis"])
    legs=cfg["runner"]["legs"]
    contact=read(args.contact)["contact"]
    source=rows(args.results/r["contact"])
    travel={row["leg"]:float(row["lateral_travel_m"])*1000 for row in source
            if row["policy"]==d["names"][-1] and float(row["command"])==p["target"]
            and float(row["mu"])==p["nominal_mu"]}
    records=[row for row in rows(args.results/r["comparison"]) if int(row["segment"])==ix]
    assert all(float(row["cy"])==seq[ix][lat] for row in records)
    fig=plt.figure(figsize=(11,5.5))
    heading(fig,d,"横移时的轮胎侧滑与减速偏航",
            "两项独立仿真   ·   左图记录轮胎接触点滑动，右图记录减速后机身朝向的变化")
    ax=fig.add_axes([.055,.245,.345,.435])
    ax.set_title(f"{d['names'][-1]}   /   累计绝对侧滑距离（mm）",loc="left",fontsize=13,pad=15,weight="bold")
    vals=[travel[k] for k in legs]
    bars=ax.bar(r["wheels"],vals,color=d["palette"][-1],width=.62)
    ax.set_ylim(0,max(vals)*1.22)
    ax.set_yticks([])
    ax.tick_params(pad=7)
    ax.bar_label(bars,fmt="%.1f",padding=4,fontsize=13,weight="bold")
    fig.text(.05,.10,f"摩擦系数 {p['nominal_mu']}，以 {p['target']} m/s 横移 {p['command_s']:g} 秒。",fontsize=11,color=d["muted"])
    fig.text(.05,.045,f"仅统计轮载至少 {contact['load_n']:g} N 的时段。",fontsize=11,color=d["muted"])
    ax=fig.add_axes([.52,.245,.43,.435])
    ax.set_title(f"从 {seq[ix-1][lat]} 降至 {seq[ix][lat]} m/s   /   偏航峰值（°）",
                 loc="left",pad=15,fontsize=13,weight="bold")
    ax.grid(axis="y",color=d["grid"])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
    tags=[]
    for j,name in enumerate(d["policies"]):
        pts=sorted((float(row["mu"]),math.degrees(float(row["max_abs_yaw"])))
                   for row in records if row["policy"]==name)
        x,y=map(np.array,zip(*pts))
        assert np.allclose(x,protocol["mus"])
        color=d["palette"][j]
        ax.plot(x,y,marker=["s","o"][j],color=color,lw=2,markersize=5,label=d["names"][j])
        k=y.argmax()
        tags.append((x[k],y[k],color,j))
    for x,y,color,j in tags:
        ax.annotate(f"{y:.2f}°",(x,y),xytext=((6 if j==0 else -6),7),textcoords="offset points",
                    color=color,weight="bold",fontsize=12,ha="left" if j==0 else "right")
    ax.legend(loc="upper left",frameon=False,fontsize=11,handlelength=1.3)
    ax.set_ylim(0,max(x[1] for x in tags)*1.24)
    ax.tick_params(pad=7,labelsize=11)
    fig.text(.52,.10,f"横轴为摩擦系数，比较 {len(protocol['mus'])} 种地面条件。",fontsize=11,color=d["muted"])
    fig.text(.52,.045,"减速后原厂几乎停止横移，需结合速度解读。",fontsize=11,color=d["muted"])
    fig.savefig(args.out/"review.png",dpi=d["dpi"])
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("config","media","study","data","results","contact","sequence","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    cfg,sty=read(args.config),read(args.media)
    setup(sty["display"])
    plot_match(args,cfg,sty["display"])
    plot_review(args,cfg,sty["display"],sty["review"])
