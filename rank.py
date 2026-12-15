"""Learn offline rankings of paired rollouts from the same initial condition."""
import argparse
import copy
import csv
import gzip
import json
from pathlib import Path
import time
import tomllib

import numpy as np


def read(path):
    return tomllib.loads(path.read_text())


def fields(data, keys):
    return np.array([[float(row[key]) for key in keys] for row in data])


def score(y, cfg):
    goal = np.array([cfg["goal"].get(k, 0.) for k in cfg["scale"]])
    return (np.abs(y-goal) / list(cfg["scale"].values())).sum(axis=-1)


def pool(spec, cfg):
    rng = np.random.default_rng(cfg["pool_seed"])
    lo, hi = np.array(list(spec["bounds"].values())).T
    return rng.uniform(lo,hi,(cfg["pool_size"],len(lo)))


def features(x, keys):
    phase = keys.index("start")
    return np.column_stack((np.delete(x,phase,axis=1),np.sin(x[:,phase]),np.cos(x[:,phase])))


def train(x,y,xp,c,method,seed,device,out):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    def vector(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    mx,my=x.mean(0),y.mean(0)
    sx,sy=[np.maximum(data.std(0),c["floor"]) for data in (x,y)]
    xp=vector((xp-mx)/sx)
    x,y=vector((x-mx)/sx),vector((y-my)/sy)
    w,z=c["width"],c["latent"]
    # Identical predictor and readout in both arms. A separate autoencoder
    # anchors the target representation against collapse in both runs.
    pred=nn.Sequential(nn.Linear(x.shape[1],w),nn.SiLU(),nn.Linear(w,w),
                       nn.SiLU(),nn.Linear(w,z)).to(device)
    def net(i,o):
        return nn.Sequential(nn.Linear(i,w),nn.SiLU(),nn.Linear(w,o)).to(device)
    head=net(z,y.shape[1])
    enc,dec=net(y.shape[1],z),net(z,y.shape[1])
    ema=copy.deepcopy(enc).requires_grad_(False)
    modules=nn.ModuleDict(dict(pred=pred,head=head,enc=enc,dec=dec))
    opt=torch.optim.AdamW(modules.parameters(),lr=c["lr"])
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,c["updates"])
    for _ in range(c["updates"]):
        ix=torch.randint(len(x),(c["batch"],),device=device)
        target=y[ix]
        latent=pred(x[ix])
        loss=F.mse_loss(head(latent),target)+F.mse_loss(dec(enc(target)),target)
        if method=="jepa":
            # Paired differences compare two macro-actions from a common reset.
            anchor=ema(target)
            dh,dt=(v-v.roll(1,0) for v in (latent,anchor))
            loss=loss+c["align"]*F.smooth_l1_loss(dh,dt)
            loss=loss+c["direction"]*(1-F.cosine_similarity(dh,dt).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        decay.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),enc.parameters()):
                a.lerp_(b,1-c["ema"])
    torch.save(dict(net=modules.state_dict(),ema=ema.state_dict()),out/f"{method}-{seed}.pt")
    with torch.no_grad():
        return head(pred(xp)).cpu().numpy()*sy+my


def main():
    args=argparse.ArgumentParser(description=__doc__)
    for key in ("config","gait","out"):
        args.add_argument("--"+key,type=Path,required=True)
    group=args.add_mutually_exclusive_group(required=True)
    group.add_argument("--train",type=Path)
    group.add_argument("--picked",type=Path)
    a=args.parse_args()
    spec,cfg=read(a.gait),read(a.config)
    c=cfg["learner"]
    keys=list(spec["bounds"])
    raw=pool(spec,c)
    if a.picked:
        chosen=json.loads(a.picked.read_text())
    else:
        import torch
        start=time.monotonic()
        device="cuda" if torch.cuda.is_available() else "cpu"
        print(torch.__version__,device,np.__version__,flush=True)
        a.out.mkdir(parents=True,exist_ok=False)
        with gzip.open(a.train,"rt") as f:
            data=list(csv.DictReader(f))
        x=features(fields(data,keys),keys)
        xp=features(raw,keys)
        y=fields(data,cfg["scale"])
        np.savez(a.out/"standardize.npz",x=x,y=y)
        chosen={}
        for method in ("plain","jepa"):
            yp=np.mean([train(x,y,xp,c,method,s,device,a.out) for s in c["seeds"]],0)
            ranking=score(yp,cfg)
            chosen[method]=ranking.argsort()[:c["k"]].tolist()
            np.save(a.out/f"{method}.npy",yp)
            print(method,round(time.monotonic()-start,2),flush=True)
        chosen["random"]=list(range(c["k"]))
        print(json.dumps(chosen))
        (a.out/"picked.json").write_text(json.dumps(chosen))
    dest=a.out if a.picked else a.out/"candidates.csv"
    with dest.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["method","index",*spec["gait"]])
        writer.writeheader()
        for method,group in chosen.items():
            for i in group:
                writer.writerow(dict(method=method,index=i,**(spec["gait"] | dict(zip(keys,raw[i])))))


if __name__=="__main__":
    main()
