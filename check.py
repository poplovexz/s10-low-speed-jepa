"""Check evidence integrity and summarize measured signs, not bounty acceptance."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gait import read
from sim import cases, digest


def require(test, what):
    if not test:
        raise ValueError(what)


def load(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("results","policy","config","study"):
        cli.add_argument("--"+key,type=Path,required=True)
    a=cli.parse_args()
    cfg,study=read(a.config),read(a.study)
    p=cfg["protocol"]
    hashes=dict(candidate=digest(a.policy),factory=cfg["source"]["sha256"])
    parity=json.loads((a.results/"parity.json").read_text())
    require(parity["policy"]==hashes["candidate"] and parity["replayed"]>0
            and parity["high_samples"]==study["compare"]["uniform_samples"]
            and parity["high_max"]==parity["replay_max"]==0,"replay or parity mismatch")
    for k in ("nominal","compat"):
        meta=a.results/k/"manifest.json"
        if k=="nominal" or meta.exists():
            require(json.loads(meta.read_text())["policy_sha256"]==hashes["candidate"],"model")
    sizes={"sweep":sum(1 for _ in cases(p,False)),
           "stress":study["stress"]["trials"]*len(p["axes"])*len(study["stress"]["signs"]),
           "steps":int(np.prod([len(v) for v in study["steps"].values() if isinstance(v,list)]))}
    for kind in ("sequence","return","endurance"):
        spec=read(Path(__file__).with_name(kind+".toml"))["cycle"]
        sizes[kind]=len(spec["mus"])*len(spec["commands"])
    fields=dict(zip(p["axes"],cfg["study"]["labels"]))
    for kind,count in sizes.items():
        data=load(a.results/(kind+".csv"))
        meta=a.results/(kind+".json")
        require(len(data)==count*len(hashes),kind+" count")
        if "sha" not in data[0]:
            params=json.loads(meta.read_text())
            require(params["policies"]==hashes and params["config"]==digest(a.config)
                    and params["study"]==digest(a.study),kind+" provenance")
        else:
            require(all(r["sha"]==hashes[r["policy"]] for r in data),kind+" hash")
        groups={}
        for key in hashes:
            rows=[r for r in data if r["policy"]==key]
            require(len(rows)==count,kind+" policy count")
            ids=[(r["mu"],r.get("id"),r.get("segment"),r.get("axis"),r.get("command")) for r in rows]
            require(len(set(ids))==count,kind+" duplicates")
            groups[key]=ids
            print(kind,key,"total",count,"flags",sum(int(r["failed"]) for r in rows))
            if kind=="steps":
                print("cleared",sum(int(r["cleared"]) for r in rows))
            if kind in ("sweep","stress"):
                target=[r for r in rows if abs(float(r["command"]))==p["target"]]
                correct=sum(float(r["command"])*float(r[fields[r["axis"]]])>0 for r in target)
                print("signed target",correct,"of",len(target))
                for axis,measure in fields.items():
                    vals=[float(r[measure]) for r in target if r["axis"]==axis and float(r["command"])>0]
                    print(axis,"min, mean, max",*[round(x,6) for x in (min(vals),np.mean(vals),max(vals))])
        require(groups["factory"]==groups["candidate"],kind+" pairing")


if __name__=="__main__":
    main()
