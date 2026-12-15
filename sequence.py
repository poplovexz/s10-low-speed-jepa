"""Continuous commands without resets to expose transitions and path dependence."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gait import read
from sim import FlatSim, steps, digest


def run(task):
    cfg,spec,xml,policy,name,mu=task
    p=cfg["protocol"]
    dt=cfg["runner"]["policy_dt"]
    sim=FlatSim(cfg,xml,policy)
    sim.reset(mu)
    for _ in range(steps(p["warmup_s"],dt)):
        sim.advance(np.zeros(len(p["axes"])),False)
    n=steps(spec["duration"],dt)
    start=steps(spec["exclude"],dt)
    result=[]
    for i,cmd in enumerate(spec["commands"]):
        rows=[sim.advance(np.array(cmd),True) for _ in range(n)]
        _,_,motion,pose,tau2=[np.stack(v) for v in zip(*rows)]
        yaw=np.unwrap(pose[:,2])
        tilt=np.rad2deg(np.arccos(pose[:,4].clip(-1,1)))
        vx,vy,wz,slip=motion[start:].mean(0)
        result.append(dict(policy=name,sha=digest(policy),mu=mu,segment=i,
                           cx=cmd[0],cy=cmd[1],cw=cmd[2],vx=vx,vy=vy,wz=wz,slip=slip,
                           max_abs_yaw=np.abs(yaw-yaw[0]).max(),peak_tilt_deg=tilt.max(),
                           min_z=pose[:,3].min(),torque_sq_s=tau2.sum()*dt,
                           failed=int(tilt.max()>p["max_tilt_deg"] or pose[:,3].min()<p["min_height_m"])))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","config","sequence","policy","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--workers",type=int,required=True)
    a=parser.parse_args()
    cfg,spec=read(a.config),read(a.sequence)["cycle"]
    src=cfg["source"]
    models=dict(factory=a.root/src["policy"],candidate=a.policy)
    jobs=[(cfg,spec,a.root/src["model"],model,name,mu)
          for name,model in models.items() for mu in spec["mus"]]
    with a.out.open("x",newline="") as f,ProcessPoolExecutor(a.workers) as pool:
        for i,batch in enumerate(pool.map(run,jobs)):
            if not i:
                writer=csv.DictWriter(f,fieldnames=list(batch[0]))
                writer.writeheader()
            writer.writerows(batch)
