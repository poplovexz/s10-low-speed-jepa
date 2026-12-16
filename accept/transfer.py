"""Compare start conditions for the same commands, including untrained high grip levels."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from gait import read
from sim import digest,steps
from v6.fast import Batch


def run(job):
    plan,policy,axis,profile,mu=job
    cfg=read(Path(plan['config']))
    common=read(Path(plan['bench']))['common']
    limits=read(Path(plan['verification']))['verification']
    short=read(Path(plan['reference']))['short']
    r,p=cfg['runner'],cfg['protocol']
    s=Batch(cfg,Path(plan['root'])/cfg['source']['model'],policy)
    s.setup(Path(plan['lib']),common['load_n'])
    zero=np.zeros(len(p['axes']))
    cmd=zero.copy()
    cmd[p['axes'].index(axis)]=p['target']
    if profile=='short':
        s.reset(mu)
        s.d.qpos[2]=short['height']
        s.tick=r['ramp_steps']
        s.rest=s.rest.astype('f')
        s.scale=s.scale.astype('f')
        for _ in range(steps(short['warm'],r['policy_dt'])):
            s.step(zero)
        duration,skip=short['duration'],short['exclude']
    elif profile=='ramp':
        s.prepare(mu,[(p['warmup_s'],tuple(zero))])
        duration,skip=p['command_s'],p['exclude_s']
    else:
        raise ValueError(profile)
    motion=s.measure(cmd,duration,skip)
    stop=s.measure(zero,p['stop_s'],0.)
    speed=motion[dict(Y='vy',Yaw='wz')[axis]]
    ratio=speed/p['target']
    lo,hi=limits['ratio']
    good=lo<=ratio<=hi
    yaw=np.degrees(motion['peak'])
    heading_ok=axis!='Y' or yaw<=limits['max_yaw_deg']
    finite=np.isfinite([*motion.values(),*stop.values()]).all()
    safe=finite and min(motion['height'],stop['height'])>=p['min_height_m'] and (
        np.degrees(max(motion['tilt'],stop['tilt']))<=p['max_tilt_deg'])
    return dict(sha=digest(policy),axis=axis,profile=profile,mu=mu,cmd=p['target'],duration=duration,
                skip=skip,actual=speed,ratio=ratio,peak_abs_yaw_deg=yaw,heading_ok=int(heading_ok),
                speed_ok=int(good),failed=int(not safe),passed=int(good and heading_ok and safe),
                stop_yaw_deg=np.degrees(stop['peak']),stop_force=stop['impact'],**motion)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('plan','model','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    a=cli.parse_args()
    spec=read(a.plan)
    cases=spec['scenarios']
    grid=product(cases['axes'],cases['profiles'],cases['friction'])
    with a.out.open('x',newline='') as f,ProcessPoolExecutor(a.workers) as pool:
        for j,row in enumerate(pool.map(run,((spec,a.model,*x) for x in grid))):
            if not j:
                writer=csv.DictWriter(f,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
