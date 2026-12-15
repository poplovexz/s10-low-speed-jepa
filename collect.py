"""Collect randomized stride responses using only the 57 SDK channels as features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import onnx
import onnxruntime as ort

from gait import build, read
from sim import FlatSim, steps
from verify import Perturbed, tasks


def episode(args):
    cfg, spec, control, root, row, stride = args
    p, r, src = cfg["protocol"], cfg["runner"], cfg["source"]
    plant = FlatSim(cfg, root/src["model"], root/src["policy"])
    overrides={k:stride for k in spec["observer"]["features"]}
    model = build(onnx.load(root/src["policy"]),cfg,control["design"],
                  control["gait"] | overrides,
                  standalone=True)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads = p["threads"]
    plant.net=ort.InferenceSession(model.SerializeToString(),opts,providers=["CPUExecutionProvider"])
    m=plant.model
    m.body_mass[plant.base]*=row["mass_ratio"]
    m.body_inertia[plant.base]*=row["mass_ratio"]
    m.body_ipos[plant.base,1]+=row["com_shift_y"]
    mj.mj_setConst(m,mj.MjData(m))
    plant.kd*=row["kd_ratio"]
    output=p["axes"].index(spec["observer"]["measure"])
    spec=spec["stress"]
    pipeline=Perturbed(plant,row["delay"],spec["gyro_noise"],spec["seed"]+row["id"])
    seen=[]
    orig=plant.net.run

    def observe(names, feed):
        seen.append(feed[r["input"]][0].copy())
        return orig(names,feed)

    plant.net.run=observe
    plant.net=pipeline
    cmd=np.zeros(len(p["axes"]))
    index=p["axes"].index(row["axis"])
    cmd[index]=row["command"]
    _,_,motion,_,_=plant.episode(row["mu"],cmd)
    a,b=[steps(p[k],r["policy_dt"]) for k in ("exclude_s","command_s")]
    return np.array(seen[-len(motion):])[a:b],motion[a:b,output],row["command"],stride,row["id"]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("config","study","gait","root","out"):
        cli.add_argument("--"+key,required=True,type=Path)
    cli.add_argument("--workers",required=True,type=int)
    a=cli.parse_args()
    cfg,spec,ctrl=map(read,(a.config,a.study,a.gait))
    train=spec["observer"]
    cfg["protocol"].update(train["timing"])
    rng=np.random.default_rng(train["seed"])
    jobs=[]
    for row in tasks(cfg,spec,"stress"):
        if row["axis"]!=train["axis"]:
            continue
        key=train["features"][0 if row["command"]>0 else -1]
        stride=ctrl["gait"][key]+rng.uniform(*train["offset"])
        jobs.append((cfg,spec,ctrl,a.root,row,stride))
    with ProcessPoolExecutor(a.workers) as pool:
        obs,vel,cmd,stride,ids=map(np.array,zip(*pool.map(episode,jobs)))
    with a.out.open("xb") as f:
        np.savez_compressed(f,x=obs,y=vel,cmd=cmd,stride=stride,ids=ids)
    print(obs.shape,vel.shape,vel.mean(axis=1).min(),vel.mean(axis=1).max())


if __name__=="__main__":
    main()
