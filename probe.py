"""Offline S10 auxiliary-loss ablation. Does not update or deploy a controller."""
import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("plain", "raw", "future", "delta", "shuffled", "hybrid")


def load_episodes(root, cfg):
    p, r, h = cfg["protocol"], cfg["runner"], cfg["study"]["horizon_steps"]
    n = round(p["command_s"] / r["policy_dt"])
    if not 0 < h < n or set(p["train_mu"]) & set(p["test_mu"]):
        raise ValueError("Invalid horizon or split")
    with (root/"metrics.csv").open() as stream:
        meta = list(csv.DictReader(stream))
    expected = (len(p["train_mu"]) + len(p["test_mu"])) * (1 + len(p["axes"])*len(p["sweep"]))
    if len(meta) != expected or len(set((a["mu"],a["axis"],a["command"]) for a in meta)) != expected:
        raise ValueError("Need the complete sweep, with unique conditions")
    parts = []
    for row in meta:
        if int(row["failed"]):
            raise ValueError("Investigate failed trajectories before fitting the probe")
        with np.load(root/f"{row['id']}.npz") as z:
            obs = z["obs"][:n]
            action = z["action"][:n]
            motion = z["motion"][:n]
            cmd = z["cmd"]
        # SDK fields are omega, gravity, command, joint offsets, velocities, previous action.
        k = len(cmd)
        width = action.shape[1]
        cmd_obs = obs[:,2*k:3*k]
        if not np.allclose(cmd_obs, cmd) or not np.allclose(action[:-1], obs[1:,-width:]):
            raise ValueError("Command or action misalignment")
        sensors = np.concatenate([obs[:,:2*k], obs[:,3*k:-width]],axis=1)
        context = np.concatenate([cmd_obs,obs[:,-width:],action],axis=1)
        future_mean = (np.cumsum(motion,axis=0)[h:] - np.cumsum(motion,axis=0)[:-h]) / h
        parts.append([sensors[:-h],context[:-h],sensors[h:],future_mean])
    arrays = [np.stack(block).astype(np.float32) for block in zip(*parts)]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Invalid sensor values")
    return meta, arrays


def split_masks(meta, p):
    train = np.array([float(r["mu"]) in p["train_mu"] for r in meta])
    test = np.array([float(r["mu"]) in p["test_mu"] for r in meta])
    if not np.all(train ^ test) or not test.any() or not train.any():
        raise ValueError("Overlapping or missing friction groups")
    masks = {"all":test}
    for axis in p["axes"]:
        masks[axis] = test & np.array([r["axis"]==axis and np.isclose(float(r["command"]),p["target"])
                                     for r in meta])
    masks["still"] = test & np.array([r["axis"]=="still" for r in meta])
    masks["Y_sweep"] = test & np.array([r["axis"]=="Y" for r in meta])
    if any(not m.any() for m in masks.values()):
        raise ValueError("Missing a target evaluation condition")
    return train, masks


def norm_data(arrays, train, cfg, device):
    def stats(a):
        return a[train].mean((0,1)), a[train].std((0,1)).clip(min=cfg["floor_std"])
    x, context, future, y = arrays
    xstat, cstat, ystat = stats(x), stats(context), stats(y)
    def normalize(a, pair):
        return torch.as_tensor((a-pair[0])/pair[1],device=device)
    tensors = [normalize(a,s) for a,s in zip(arrays,[xstat,cstat,xstat,ystat])]
    return tensors, torch.as_tensor(ystat[1],device=device), dict(x=xstat,c=cstat,y=ystat)


def mlp(n, width, out):
    return nn.Sequential(nn.Linear(n,width),nn.ELU(),nn.Linear(width,out))


class Probe(nn.Module):
    def __init__(self, dims, cfg):
        super().__init__()
        x, c, _, y = dims
        w, z = cfg["hidden"], cfg["latent"]
        self.encoder = nn.Sequential(mlp(x,w,z),nn.LayerNorm(z))
        self.readout = mlp(z+c,w,y)
        self.predictor = mlp(z+c,w,z)
        self.raw = mlp(z+c,w,x)
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)

    def features(self,x,c):
        return torch.cat([self.encoder(x),c],dim=-1)

    def loss(self, batch, mode, cfg):
        x, c, xf, y = batch
        features = self.features(x,c)
        task = F.mse_loss(self.readout(features),y)
        if mode == "plain":
            return task
        if mode == "raw":
            aux = F.mse_loss(self.raw(features),xf-x)
        else:
            with torch.no_grad():
                target = self.teacher(xf)
                if mode != "future":
                    target = target-self.teacher(x)
                if mode == "shuffled":
                    target = target.roll(1,0)
            pred = self.predictor(features)
            aux = F.mse_loss(pred,target)
            if mode == "hybrid":
                aux = aux + hybrid(pred,target,cfg)
        return task + cfg["aux_weight"]*aux

    @torch.no_grad()
    def update(self,momentum):
        for dst,src in zip(self.teacher.parameters(),self.encoder.parameters()):
            dst.lerp_(src,1-momentum)


def hybrid(pred, target, cfg):
    # Direction, magnitude, and linear CKA. Exclude near-zero displacements from direction.
    norms = target.norm(dim=-1)
    direction = 1-F.cosine_similarity(pred,target)
    valid = (norms>cfg["floor_std"]).float()
    direction = (direction*valid).sum()/valid.sum().clamp_min(1)
    norm = F.smooth_l1_loss(pred.norm(dim=-1),norms)
    a, b = pred-pred.mean(0), target-target.mean(0)
    cka = (a.T@b).square().sum()/((a.T@a).norm()*(b.T@b).norm()).clamp_min(cfg["floor_std"])
    return cfg["direction"]*direction + cfg["magnitude"]*norm + cfg["cka"]*(1-cka)


def summarize(error, masks, labels):
    return {group:dict(zip(labels,error[mask].mean(0).tolist())) for group,mask in masks.items()}


def fit(mode, seed, data, train, masks, cfg, scale, out):
    device = scale.device
    torch.manual_seed(seed)
    model = Probe([a.shape[-1] for a in data],cfg).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=cfg["lr"])
    flat = [a[train].flatten(0,1) for a in data]
    # Same sequence of minibatches across all treatments in this seed.
    rng = torch.Generator(device=device).manual_seed(seed)
    indices = torch.randint(len(flat[0]),(cfg["updates"],cfg["batch"]),generator=rng,device=device)
    for ids in indices:
        loss = model.loss([a[ids] for a in flat],mode,cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.update(cfg["ema"])
    model.eval()
    with torch.no_grad():
        x,c,_,y = data
        err = ((model.readout(model.features(x,c))-y)*scale).abs().mean(1).cpu().numpy()
        if not np.isfinite(err).all():
            raise ValueError("Invalid error")
        z = model.encoder(flat[0])
        s = torch.linalg.svdvals(z-z.mean(0)).square()
        prob = s/s.sum().clamp_min(cfg["floor_std"])
        rank = torch.exp(-torch.special.xlogy(prob,prob).sum()).item()
        spread = z.std(0).mean().item()
    torch.save(model.state_dict(),out/f"{mode}-{seed}.pt")
    np.save(out/f"{mode}-{seed}.npy",err)
    return dict(mode=mode,seed=seed,rank=rank,spread=spread,mae=summarize(err,masks,cfg["labels"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--device",required=True)
    parser.add_argument("--config",required=True,type=Path)
    args = parser.parse_args()
    import tomllib
    manifest = json.loads((args.data/"manifest.json").read_text())
    cfg = manifest["config"]
    study = tomllib.loads(args.config.read_text())["study"]
    meta,arrays = load_episodes(args.data,cfg)
    train, masks = split_masks(meta,cfg["protocol"])
    data, scale, stats = norm_data(arrays,train,study,args.device)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    np.savez(out/"stats.npz",**stats)
    device = torch.device(args.device)
    hardware = torch.cuda.get_device_name(device) if device.type=="cuda" else str(device)
    print(hardware,torch.__version__,int(train.sum()),"train",int((~train).sum()),"test",flush=True)
    summary=dict(manifest=manifest, study=study, torch=torch.__version__, device=hardware,
                 sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), results=[])
    # Command-only lookup from training episodes is a useful check for near-static trajectories.
    cmd = np.stack([a[0,:len(cfg["protocol"]["axes"])] for a in arrays[1]])
    lookup = np.stack([arrays[-1][train & np.all(cmd==c,axis=1)].mean((0,1)) for c in cmd])
    error = np.abs(arrays[-1]-lookup[:,None,:]).mean(1)
    summary["lookup"] = summarize(error,masks,study["labels"])
    start = time.monotonic()
    for seed in study["seeds"]:
        for mode in MODES:
            row = fit(mode,seed,data,train,masks,study,scale,out)
            summary["results"].append(row)
            summary["seconds"] = time.monotonic()-start
            (out/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
            print(seed,mode,"Y",*[f"{v:.6f}" for v in row["mae"]["Y"].values()],flush=True)
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["group","metric","lookup",*MODES])
        for group in masks:
            for label in study["labels"]:
                vals = [np.mean([row["mae"][group][label] for row in summary["results"] if row["mode"]==m])
                        for m in MODES]
                w.writerow([group,label,summary["lookup"][group][label],*vals])
    print("Done",len(summary["results"]),round(summary["seconds"],2),"s",flush=True)


if __name__=="__main__":
    main()
