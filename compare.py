"""Compare paired lateral trials for frozen revisions, preserving the pair key."""
import argparse
import csv
from pathlib import Path

import numpy as np

from gait import read


def load(path, expected):
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    keys=("id","mu","mass_ratio","com_shift_y","kd_ratio","delay","command","axis")
    pairs={tuple(row[k] for k in keys):row for row in rows}
    if len(pairs)!=len(rows) or len(rows)!=expected:
        raise ValueError(f"Incomplete or duplicated scenario in {path}")
    return pairs


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("old","new","study","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--versions",nargs=2,default=("V1","V2"))
    a=cli.parse_args()
    stress=read(a.study)["stress"]
    expected=stress["trials"]*len(stress["signs"])
    before,after=[load(src,expected) for src in (a.old,a.new)]
    if before.keys()!=after.keys():
        raise ValueError("Trials are not matched")
    summary=[]
    for sign in stress["signs"]:
        for name,rows in zip(a.versions,(before,after)):
            group=[rows[k] for k in before if np.sign(float(rows[k]["command"]))==sign]
            if len(group)!=stress["trials"]:
                raise ValueError("Invalid sign counts")
            def col(key):
                return np.array([float(r[key]) for r in group])
            error=abs(col("vy")-col("command"))
            summary.append(dict(version=name,sign=sign,n=len(group),
                mean_vy=col("vy").mean(),vy_mae=error.mean(),max_speed_error=error.max(),
                mean_abs_end_yaw_deg=np.rad2deg(abs(col("yaw"))).mean(),
                worst_peak_yaw_deg=np.rad2deg(col("max_abs_yaw")).max(),
                slip=col("slip").mean(),wrong=int((col("vy")*sign<=0).sum()),
                failed=int(col("failed").sum())))
    with a.out.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__=="__main__":
    main()
