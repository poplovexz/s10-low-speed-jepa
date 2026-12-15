"""Fit a linear readout of proprioceptive moments with a within-cycle penalty."""
import argparse
import json
from pathlib import Path

import numpy as np
from gait import read


def parameters(x, y, cfg):
    average = x.mean(1)
    centered = average-average.mean(0)
    dynamic = (x-average[:, None]).reshape(-1,x.shape[-1])
    target = y.mean(1)
    regularizer = cfg["instant"] * (dynamic.T@dynamic) / len(dynamic)
    ridge = cfg["ridge"] * np.eye(x.shape[-1])
    weight = np.linalg.solve(centered.T@centered/len(x)+regularizer+ridge,
                             centered.T@(target-target.mean())/len(x))
    return weight, target.mean()-average.mean(0)@weight


def metrics(x, y, params):
    w,b=params
    pred=x@w+b
    err=pred.mean(1)-y.mean(1)
    return dict(mae=float(abs(err).mean()),worst=float(abs(err).max()),
                variation=float(pred.std(1).mean()),norm=float(np.linalg.norm(w)))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("train","spec","out"):
        cli.add_argument("--"+field,required=True,type=Path)
    a=cli.parse_args()
    data=np.load(a.train)
    spec=read(a.spec)["fit"]
    selected=np.r_[tuple(slice(*k) for k in spec["channels"])]
    x=data["x"][:,:,selected].astype(float)
    x=np.concatenate([x,x*x,np.abs(x)],-1)
    result={"channels":selected.tolist()}
    for key,sign in (("positive",1),("negative",-1)):
        group=data["cmd"]*sign>0
        train=group & (data["ids"]%spec["folds"]!=0)
        test=group & ~train
        candidate=parameters(x[train],data["y"][train],spec)
        stats=metrics(x[test],data["y"][test],candidate)
        print(key,stats)
        weight,bias=parameters(x[group],data["y"][group],spec)
        result[key]={"weight":weight.tolist(),"bias":float(bias),"validation":stats}
    with a.out.open("x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
