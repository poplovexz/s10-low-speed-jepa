"""Re-rank candidates using real closed-loop validation results. Lower is better."""
import argparse
import csv
from pathlib import Path

import numpy as np

from rank import fields, read, score


def choose(args):
    cfg=read(args.config)
    spec=read(args.gait)
    with args.candidates.open() as f:
        candidates=list(csv.DictReader(f))
    with args.metrics.open() as f:
        rows=list(csv.DictReader(f))
    validate=cfg["validate"]
    weight=validate["worst"]
    result=[]
    for i,row in enumerate(candidates):
        block=[r for r in rows if int(r["id"])==i]
        if [float(r["mu"]) for r in block]!=validate["mu"]:
            raise ValueError("Expected one validation per friction")
        if any(float(r[k])!=float(row[k]) for r in block for k in spec["gait"]):
            raise ValueError("Parameter mismatch")
        values=score(fields(block,cfg["scale"]),cfg)
        if any(int(r[a+"_failed"]) for a in spec["sample"]["axes"] for r in block):
            values[:]=np.inf
        result.append(dict(id=i,method=row["method"],index=row["index"],
                           score=values.mean()*(1-weight)+weight*values.max(),
                           lateral_mae=np.abs(fields(block,["Y_vy"])-cfg["goal"]["Y_vy"]).mean(),
                           turn_mae=np.abs(fields(block,["Yaw_wz"])-cfg["goal"]["Yaw_wz"]).mean(),
                           yaw_rate_abs=np.abs(fields(block,["Y_wz"])).mean()))
    with args.out.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    for method in sorted({r["method"] for r in result}):
        group=[r for r in result if r["method"]==method]
        print(method,"best",min(group,key=lambda r:r["score"]))
        print("means", {k:float(np.mean([r[k] for r in group])) for k in list(group[0])[3:]})
    winner=min(result,key=lambda r:r["score"])
    if not np.isfinite(winner["score"]):
        raise ValueError("No feasible candidate")
    best=candidates[winner["id"]]
    text=args.gait.read_text().split("[gait]")[0]+"[gait]\n"
    args.selected.write_text(text+"".join(f"{k} = {best[k]}\n" for k in spec["gait"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("config","gait","candidates","metrics","out","selected"):
        parser.add_argument("--"+key,type=Path,required=True)
    choose(parser.parse_args())
