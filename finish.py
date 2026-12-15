"""Screen startup variants before re-testing at full length on multiple surfaces."""
from pathlib import Path
import argparse
import csv

import numpy as np

from rank import fields, read, score


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("config","gait","ranking","metrics","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--full",action="store_true")
    a=parser.parse_args()
    spec,cfg,rank=map(read,(a.gait,a.config,a.ranking))
    with a.metrics.open() as f:
        rows=list(csv.DictReader(f))
    duration=cfg["protocol"]["command_s"]
    if not a.full:
        duration=spec["sample"]["timing"].get("command_s",duration)
    rank["goal"]=rank["goals"] | {k:v*duration for k,v in rank["per_second"].items()}
    scores=score(fields(rows,rank["scale"]),rank)
    scores[fields(rows,[k+"_failed" for k in spec["sample"]["axes"]]).any(1)]=np.inf
    v=rank["validate"]
    if a.full:
        width=len(v["mu"])
        scores=scores.reshape(-1,width)
        if [float(row["mu"]) for row in rows]!=v["mu"]*v["size"]:
            raise ValueError("Missing validation scenarios")
        scores=scores.mean(1)*(1-v["worst"])+scores.max(1)*v["worst"]
        win=int(np.argmin(scores))
        if not np.isfinite(scores[win]):
            raise ValueError("No feasible candidate")
        best=rows[win*width]
        print(win,scores[win])
        text=a.gait.read_text().split("[gait]")[0]+"[gait]\n"
        a.out.write_text(text+"".join(f"{k} = {best[k]}\n" for k in spec["gait"]))
    else:
        with a.out.open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=["original_id",*spec["gait"]])
            writer.writeheader()
            for i in scores.argsort()[:v["size"]]:
                writer.writerow(dict(original_id=i,**{k:rows[i][k] for k in spec["gait"]}))


if __name__=="__main__":
    main()
