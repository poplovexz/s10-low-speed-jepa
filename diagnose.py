"""Independent signed Y rollouts for calibrating lateral body-lean compensation."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from gait import read
from sim import FlatSim, metrics, steps
from verify import Perturbed, tasks


def run(job):
    a, cfg, stress, row = job
    src=cfg["source"]
    p,r=cfg["protocol"],cfg["runner"]
    sim=FlatSim(cfg,a.root/src["model"],a.policy)
    m=sim.model
    m.body_mass[sim.base]*=row["mass_ratio"]
    m.body_inertia[sim.base]*=row["mass_ratio"]
    m.body_ipos[sim.base,1]+=row["com_shift_y"]
    mj.mj_setConst(m,mj.MjData(m))
    sim.kd*=row["kd_ratio"]
    sim.net=Perturbed(sim,row["delay"],stress["gyro_noise"],stress["seed"]+row["id"])
    cmd=np.zeros(len(p["axes"]))
    cmd[p["axes"].index(row["axis"])]=row["command"]
    rows=sim.episode(row["mu"],cmd)
    stats=metrics(rows,cfg)
    window=slice(*(steps(p[k],r["policy_dt"]) for k in ("exclude_s","command_s")))
    obs=rows[0][window]
    axes=len(cmd)
    lean=obs[:,axes+1]
    q=obs[:,3*axes:3*axes+len(r["legs"])*len(r["limb"])]
    hips=q[:,r["limb"].index("hipx")::len(r["limb"])]
    return dict(**row,**stats,lean=lean.mean(),lean_sd=lean.std(),lean_abs=np.abs(lean).mean(),
                hips=hips.mean(),roll_rate_sd=obs[:,0].std()/r["omega_scale"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","config","study","policy","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    parser.add_argument("--workers",type=int,required=True)
    a=parser.parse_args()
    cfg,study=map(read,(a.config,a.study))
    jobs=((a,cfg,study["stress"],row) for row in tasks(cfg,study,"stress") if row["axis"]=="Y")
    with a.out.open("x",newline="") as f,ProcessPoolExecutor(a.workers) as pool:
        for i,row in enumerate(pool.map(run,jobs)):
            if not i:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__=="__main__":
    main()
