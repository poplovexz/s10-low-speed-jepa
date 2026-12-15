"""Measure lateral contact speed and loaded time at every physics step."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from gait import read
from sim import FlatSim, digest, metrics, steps


class Monitor(FlatSim):
    def integrate(self):
        m,d=self.model,self.d
        live=self.begin<=self.tick<self.end
        if live:
            old=d.qvel.copy()
        super().integrate()
        if not live:
            return
        # MuJoCo's step returns contacts and transforms from before integration.
        loads=np.zeros(len(self.wheel_ids))
        drift=loads.copy()
        force=np.empty(6)
        jac=np.empty((3,m.nv))
        for i,c in enumerate(d.contact):
            if self.floor not in c.geom:
                continue
            geom=c.geom[1] if c.geom[0]==self.floor else c.geom[0]
            body=m.geom_bodyid[geom]
            if body not in self.wheel_ids:
                continue
            j=self.order[body]
            mj.mj_contactForce(m,d,i,force)
            mj.mj_jac(m,d,jac,None,c.pos,body)
            axis=d.xaxis[self.wheel_ids[body],:2]
            value=abs((jac[:2]@old)@axis)/max(np.linalg.norm(axis),np.finfo(float).eps)
            loads[j]+=force[0]
            drift[j]+=force[0]*value
        self.series.append((loads,drift))


def run(job):
    cfg,params,root,file,label,mu,sign=job
    src,p,r=cfg["source"],cfg["protocol"],cfg["runner"]
    plant=Monitor(cfg,root/src["model"],file)
    plant.begin=steps(p["warmup_s"],r["policy_dt"])
    plant.end=plant.begin+steps(p["command_s"],r["policy_dt"])
    plant.order={body:i for i,body in enumerate(plant.wheel_ids)}
    plant.series=[]
    cmd=np.zeros(len(p["axes"]))
    cmd[p["axes"].index(params["axis"])]=sign*p["target"]
    stats=metrics(plant.episode(mu,cmd),cfg)
    force,weighted=np.array(plant.series).transpose(1,0,2)
    if len(force)!=steps(p["command_s"],r["sim_dt"]):
        raise ValueError("Incomplete high frequency record")
    speed=np.divide(weighted,force,out=np.zeros_like(force),where=force>0)
    rows=[]
    for j,leg in enumerate(r["legs"]):
        loaded=force[:,j]>=params["load_n"]
        if not loaded.any():
            raise ValueError(f"No loaded samples for {leg}")
        rows.append(dict(policy=label,sha=digest(file),mu=mu,command=cmd.sum(),leg=leg,
            samples=len(loaded),loaded_fraction=loaded.mean(),peak_load_n=force[:,j].max(),
            lateral_speed=weighted[:,j].sum()/force[:,j].sum(),
            lateral_travel_m=speed[loaded,j].sum()*r["sim_dt"],
            fraction_over_limit=(speed[loaded,j]>params["speed_limit"]).mean(),
            vy=stats["vy"],dy=stats["dy"],failed=stats["failed"]))
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("config","study","root","old","new","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--workers",type=int,required=True)
    args=cli.parse_args()
    cfg=read(args.config)
    params=read(args.study)["contact"]
    labels=read(args.study)["contact"].get("versions",["V2","V3"])
    policies={"factory":args.root/cfg["source"]["policy"],labels[0]:args.old,labels[1]:args.new}
    jobs=[(cfg,params,args.root,file,label,mu,sign) for label,file in policies.items()
          for mu in params["mu"] for sign in params["signs"]]
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("x",newline="") as f:
        for i,rows in enumerate(pool.map(run,jobs)):
            if not i:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
