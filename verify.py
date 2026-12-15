"""Parallel forward simulations of compiled policies under matched conditions."""
import argparse
import csv
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import onnxruntime as ort

from gait import read
from sim import FlatSim, metrics, steps, cases, digest


class Perturbed:
    def __init__(self, sim, delay, noise, seed):
        self.net=sim.net
        self.r=sim.r
        self.noise=noise
        self.rng=np.random.default_rng(seed)
        self.buffer=[]
        self.delay=delay
        self.axes=len(sim.p["axes"])
        self.width=sim.model.nu

    def run(self, names, feed):
        # Lag only proprioception. Keep current command and SDK action history.
        key=self.r["input"]
        x=feed[key].copy()
        n=self.axes
        x[:,:n]+=self.rng.normal(size=(1,n))*self.noise*self.r["omega_scale"]
        self.buffer.append(x.copy())
        prev=self.buffer[max(0,len(self.buffer)-1-self.delay)]
        if len(self.buffer)>self.delay:
            self.buffer.pop(0)
        x[:,:2*n]=prev[:,:2*n]
        x[:,3*n:-self.width]=prev[:,3*n:-self.width]
        return self.net.run(names,{key:x})


def tasks(cfg,study,kind):
    p=cfg["protocol"]
    if kind=="sweep":
        for i,(mu,axis,cmd) in enumerate(cases(p,False)):
            yield dict(id=i,mu=mu,axis=axis,command=cmd.sum())
    elif kind=="steps":
        d=study[kind]
        for i,(mu,h,x) in enumerate(itertools.product(d["mu"],d["heights"],d["speeds"])):
            yield dict(id=i,mu=mu,height=h,axis="X",command=x)
    elif kind=="stress":
        d=study[kind]
        rng=np.random.default_rng(d["seed"])
        for i in range(d["trials"]):
            values={k:rng.uniform(*d[k]) for k in ["mu","mass_ratio","com_shift_y","kd_ratio"]}
            for axis,sign in itertools.product(p["axes"],d["signs"]):
                yield dict(id=i,axis=axis,command=sign*p["target"],**values,
                           delay=d["delay_frames"][i%len(d["delay_frames"])])


def add_step(xml, dest, d, row):
    tree=ET.parse(xml)
    floor=tree.find(".//geom[@type='plane']")
    friction=floor.get("friction").split()
    friction[0]=str(row["mu"])
    x,h=d["x_start"],row["height"]
    size=np.array([d["length"],d["width"],h])/2
    center=[x+size[0],0,size[2]]
    ET.SubElement(tree.find("worldbody"),"geom",type="box",size=" ".join(map(str,size)),
                  pos=" ".join(map(str,center)),friction=" ".join(friction))
    tree.write(dest)


def worker(task):
    name,policy,row,a,cfg,study=task
    p,r=cfg["protocol"],cfg["runner"]
    xml=a.root/cfg["source"]["model"]
    if a.kind=="steps":
        with TemporaryDirectory() as place:
            path=Path(place)/xml.name
            add_step(xml,path,study["steps"],row)
            sim=FlatSim(cfg,path,policy)
    else:
        sim=FlatSim(cfg,xml,policy)
    if a.kind=="stress":
        sim.model.body_mass[sim.base]*=row["mass_ratio"]
        sim.model.body_inertia[sim.base]*=row["mass_ratio"]
        sim.model.body_ipos[sim.base,1]+=row["com_shift_y"]
        mj.mj_setConst(sim.model,mj.MjData(sim.model))
        sim.kd*=row["kd_ratio"]
        s=study["stress"]
        sim.net=Perturbed(sim,row["delay"],s["gyro_noise"],s["seed"]+row["id"])
    cmd=np.zeros(len(p["axes"]))
    if row["axis"] in p["axes"]:
        cmd[p["axes"].index(row["axis"])]=row["command"]
    contacts=[]
    def contact():
        feet={sim.model.geom_bodyid[j] for pair in sim.d.contact
              if sim.floor in pair.geom for j in pair.geom}
        contacts.append([b in feet for b in sim.wheel_ids])
        return FlatSim.slip(sim)
    sim.slip=contact
    traj=sim.episode(row["mu"],cmd)
    result=dict(policy=name,**row,**metrics(traj,cfg))
    dt=r["policy_dt"]
    start,n=steps(p["exclude_s"],dt),steps(p["command_s"],dt)
    obs,act,motion,pose,tau2=traj
    window=slice(start,n)
    for k,val in zip(("vx_sd","vy_sd","wz_sd"),motion[window,:3].std(axis=0)):
        result[k]=val
    result["tilt_max_deg"]=np.rad2deg(np.arccos(np.clip(pose[:n,4],-1,1))).max()
    result["speed_peak"]=np.linalg.norm(motion[:n,:2],axis=1).max()
    result["peak_wz"]=np.abs(motion[:n,2]).max()
    result["max_drift"]=np.linalg.norm(pose[:n+1,:2]-pose[0,:2],axis=1).max()
    result["duty_min"],result["duty_max"]=np.quantile(np.mean(contacts[window],axis=0),[0,1])
    result["peak_joint_rms"]=np.sqrt(tau2[:n].mean(0)).max()
    qdot=obs[window,-2*sim.model.nu:-sim.model.nu][:,~sim.wheel[sim.perm]]
    result["qdot_rms"]=np.sqrt(np.square(qdot/r["speed_scale"]).mean())
    for j,torque in enumerate(np.sqrt(tau2[:n].mean(0))):
        result["rms_"+sim.model.actuator(j).name]=torque
    if a.kind=="steps":
        d=study["steps"]
        result["cleared"]=int(pose[n,0]>d["x_start"]+d["clearance"] and not result["failed"])
        result["x_at_end"]=pose[n,0]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","config","study","out","policy"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--workers",type=int,required=True)
    parser.add_argument("--kind",required=True,choices=["steps","sweep","stress"])
    a=parser.parse_args()
    cfg,study=read(a.config),read(a.study)
    policies=dict(factory=a.root/cfg["source"]["policy"],candidate=a.policy)
    hashes={name:digest(path) for name,path in policies.items()}
    if hashes["factory"]!=cfg["source"]["sha256"]:
        raise ValueError("Factory SHA mismatch")
    meta=dict(policies=hashes,mujoco=mj.__version__,ort=ort.__version__,numpy=np.__version__,
              kind=a.kind,script=digest(Path(__file__)),config=digest(a.config),study=digest(a.study),
              xml=digest(a.root/cfg["source"]["model"]))
    items=((name,path,row,a,cfg,study) for row in tasks(cfg,study,a.kind) for name,path in policies.items())
    with a.out.open("x",newline="") as f, ProcessPoolExecutor(a.workers) as pool:
        for i,row in enumerate(pool.map(worker,items)):
            if not i:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
    a.out.with_suffix(".json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    main()
