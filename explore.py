"""Paired fast evaluations. Candidate parameters and full proxy scores are saved."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from gait import read, build
from sim import FlatSim, metrics


def init(config, design, root, validation):
    global sim, base, cfg, spec, opt
    cfg, spec = read(config),read(design)
    p=cfg["protocol"]
    search=spec["sample"]
    if validation:
        search.update(read(validation)["validate"])
    p.update(search["timing"])
    src=cfg["source"]
    base=onnx.load(root/src["policy"])
    sim=FlatSim(cfg,root/src["model"],root/src["policy"])
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=p["threads"]
    opt.log_severity_level=3


def evaluate(task):
    identity,params,mu,sign=task
    par=spec["gait"] | params
    model=build(base,cfg,spec["design"],par,standalone=True)
    sim.net=ort.InferenceSession(model.SerializeToString(),opt,providers=["CPUExecutionProvider"])
    p=cfg["protocol"]
    row=dict(id=identity,mu=mu,sign=sign,**par)
    for axis in spec["sample"]["axes"]:
        cmd=np.zeros(len(p["axes"]))
        cmd[p["axes"].index(axis)]=p["target"]*sign
        duty=[]
        def record_slip():
            feet={sim.model.geom_bodyid[j] for contact in sim.d.contact
                  if sim.floor in contact.geom for j in contact.geom}
            duty.append([foot in feet for foot in sim.wheel_ids])
            return FlatSim.slip(sim)
        sim.slip=record_slip
        data=sim.episode(mu,cmd)
        summary=metrics(data,cfg)
        start=round(p["exclude_s"]/cfg["runner"]["policy_dt"])
        end=round(p["command_s"]/cfg["runner"]["policy_dt"])
        active=slice(start,end)
        summary["heat"]=data[-1][active].sum(1).mean()
        summary["tilt"]=np.sqrt(np.mean(1-data[3][active,-1]**2))
        contact=np.array(duty)[active].mean(axis=0)
        summary["duty_max"]=contact.max()
        summary["duty_min"]=contact.min()
        for key, val in zip(["vx_sd","vy_sd","wz_sd"],data[2][active].std(0)):
            summary[key]=val
        for key, val in summary.items():
            row[axis+"_"+key]=val
    return row


def tasks(args,spec):
    settings=spec["sample"]
    if args.validation:
        settings.update(read(args.validation)["validate"])
    rng=np.random.default_rng(settings["seed"])
    if args.input:
        with args.input.open() as f:
            candidates=[{k:float(row[k]) for k in spec["gait"]} for row in csv.DictReader(f)]
    else:
        candidates=[{k:rng.uniform(*v) for k,v in spec["bounds"].items()} for _ in range(args.count)]
    for i,params in enumerate(candidates):
        for mu in settings["mu"]:
            for sign in settings["sign"]:
                yield i,params,mu,sign


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    for field in ("config","gait","root","out"):
        cmd.add_argument("--"+field, required=True,type=Path)
    cmd.add_argument("--workers",type=int,required=True)
    cmd.add_argument("--validation",type=Path)
    group=cmd.add_mutually_exclusive_group(required=True)
    group.add_argument("--count",type=int)
    group.add_argument("--input",type=Path)
    args=cmd.parse_args()
    with args.out.open("x",newline="") as f, ProcessPoolExecutor(
         args.workers,initializer=init,initargs=(args.config,args.gait,args.root,args.validation)) as pool:
        for i,row in enumerate(pool.map(evaluate,tasks(args,read(args.gait)))):
            if not i:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__=="__main__":
    main()
