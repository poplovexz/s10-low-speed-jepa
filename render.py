"""Render the six paired physics runs using the SDK visual XML, without ROS."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np

from gait import read
from sim import FlatSim, steps, metrics, digest


def render(job):
    a,kind,axis=job
    cfg,v=read(a.config),read(a.view)["view"]
    src,p=cfg["source"],cfg["protocol"]
    candidate=kind=="candidate"
    policy=a.policy if candidate else a.sdk/src["policy"]
    if not candidate and digest(policy)!=src["sha256"]:
        raise ValueError("Factory hash mismatch")
    s=FlatSim(cfg,a.sdk/src["model"],policy)
    m=s.model
    m.vis.global_.offwidth=v["width"]
    m.vis.global_.offheight=v["height"]
    m.vis.quality.offsamples=v["off_samples"]
    m.vis.quality.shadowsize=v["shadow_size"]
    m.mat_texrepeat[m.geom_matid[s.floor]]=v["floor_repeat"]
    camera=mj.MjvCamera()
    option=mj.MjvOption()
    option.geomgroup[v["hidden_group"]]=0
    dt=cfg["runner"]["policy_dt"]
    every=steps(1/v["fps"],dt)
    count=steps(p["command_s"],dt)
    stop=steps(p["stop_s"],dt)
    cmd=np.eye(len(p["axes"]))[axis]*p["target"]
    zero=np.zeros_like(cmd)
    s.reset(p["nominal_mu"])
    for i in range(steps(p["warmup_s"],dt)):
        s.advance(zero,False)
    camera.lookat[:]=s.d.qpos[:3]
    camera.lookat[:2]+=cmd[:2]*p["command_s"]/2
    camera.lookat[2]=v["target_z"]
    camera.distance=v["distance"]
    camera.azimuth=v["azimuth"][axis]
    camera.elevation=v["elevation"][axis]
    name=p["axes"][axis]
    with (a.results/("nominal" if candidate else "factory")/"metrics.csv").open() as f:
        row=next(r for r in csv.DictReader(f) if r["axis"]==name)
    key=cfg["study"]["labels"][axis]
    unit="rad/s" if name=="Yaw" else "m/s"
    title=f"S10  /  {kind.upper()}     {name}  +{p['target']} {unit}"
    foot=f"Mean {key}  {float(row[key]):+.5f} {unit}"
    color="0x74F6D5" if candidate else "0xFFC586"
    font="font='"+v["font"]+"'"
    vf=[f"drawbox=color=0x101c2e@0.92:w=iw:h=44:t=fill",
        f"drawtext={font}:text='{title}':fontsize=20:fontcolor={color}:x=18:y=12",
        "drawbox=color=0x101c2e@0.92:w=iw:h=43:y=ih-43:t=fill",
        f"drawtext={font}:text='{foot}':fontsize=18:fontcolor=white:x=18:y=h-30"]
    for label,condition in [("COMMAND","lt"),("STOP","gte")]:
        vf.append(f"drawtext={font}:text='{label}':fontsize=16:fontcolor={color}:"
                  f"x=w-tw-20:y=h-29:enable='{condition}(t,{p['command_s']})'")
    dest=a.out/f"{name}-{kind}.mp4"
    command=["ffmpeg","-v","error","-nostdin","-n","-f","rawvideo","-pix_fmt","rgb24",
             "-s",f"{v['width']}x{v['height']}","-r",str(v["fps"]),"-i","pipe:0",
             "-vf",",".join(vf),"-c:v","libx264","-pix_fmt","yuv420p","-threads","1",
             "-crf",str(v["crf"]),str(dest)]
    rows=[]
    with mj.Renderer(m,v["height"],v["width"]) as renderer:
        with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
            for i in range(count+stop+1):
                if i<stop+count and i%every==0:
                    mj.mj_forward(m,s.d)
                    renderer.update_scene(s.d,camera,scene_option=option)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=False
                    process.stdin.write(renderer.render().tobytes())
                rows.append(s.advance(cmd if i<count else zero,True))
        if process.returncode!=0:
            raise RuntimeError(dest)
    summary=metrics([np.stack(v) for v in zip(*rows)],cfg)
    for metric in ("vx","vy","wz","yaw","dx","dy"):
        if abs(summary[metric]-float(row[metric]))>v["tolerance"]:
            raise ValueError((name,kind,metric,summary[metric],row[metric]))
    return dest,summary[key]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("sdk","config","policy","view","results","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--workers",type=int,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    axes=read(a.config)["protocol"]["axes"]
    jobs=[(a,kind,i) for i in range(len(axes)) for kind in ("factory","candidate")]
    with ProcessPoolExecutor(a.workers) as pool:
        for result in pool.map(render,jobs):
            print(*result,flush=True)
    inputs=[]
    groups=[]
    for i,name in enumerate(axes):
        for kind in ("factory","candidate"):
            inputs+=["-i",str(a.out/f"{name}-{kind}.mp4")]
        groups.append(f"[{2*i}:v][{2*i+1}:v]hstack=inputs=2[p{i}]")
    groups.append("".join(f"[p{i}]" for i in range(len(axes)))+f"concat=n={len(axes)}:v=1:a=0[out]")
    subprocess.run(["ffmpeg","-v","error","-n",*inputs,"-filter_complex",";".join(groups),
                    "-map","[out]","-c:v","libx264","-crf",str(read(a.view)["view"]["crf"]),
                    "-movflags","+faststart",str(a.out/"comparison.mp4")],check=True)


if __name__=="__main__":
    main()
