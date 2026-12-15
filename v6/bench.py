"""Matched V5 / V6 tests. SI units, angles in radians, delay in control frames."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
import mujoco as mj
import numpy as np
from gait import read
from sim import digest
from v6.fast import Batch
from verify import Perturbed


def jobs(cfg,study,sections):
    p=cfg['protocol']
    for kind in sections:
        s=study[kind]
        if kind=='transition':
            seq=read(Path(s['sequence']))['cycle']
            for mu in seq['mus']:
                yield dict(kind=kind,mu=mu,cmd=seq['commands'][s['post']],
                           pre=[(seq['duration'],tuple(seq['commands'][s['pre']]))],
                           duration=seq['duration'],exclude=seq['exclude'])
        elif kind=='brake_holdout':
            seq=read(Path(s['sequence']))['cycle']
            for mu,speed,t in itertools.product(s['frictions'],s['speeds'],s['durations']):
                yield dict(kind=kind,mu=mu,cmd=seq['commands'][s['post']],
                           pre=[(t,(0.,speed,0.))],duration=seq['duration'],exclude=seq['exclude'])
        elif kind=='holdout':
            rng=np.random.default_rng(s['seed'])
            for i in range(s['trials']):
                env={k:rng.uniform(*s[k]) for k in ('mu','body_factor','offset','damping')}
                yield dict(kind=kind,cmd=[0.,p['target'],0.],delay=s['delays'][i%len(s['delays'])],
                           seed=s['seed']+i,noise=study['common']['noise'],**env)
        elif kind=='payload':
            for mu,mass,offset,delay in itertools.product(s['frictions'],s['masses'],s['offsets'],s['delays']):
                yield dict(kind=kind,mu=mu,cmd=[0.,p['target'],0.],mass=mass,offset=offset,delay=delay,
                           noise=study['common']['noise'])
        else:
            for mu in s['frictions']:
                for v in s['speeds']:
                    yield dict(kind=kind,mu=mu,cmd=[0.,v,0.])
                for cmd in s.get('cross',[]):
                    yield dict(kind='mixed',mu=mu,cmd=cmd)


def run(job):
    cfg,a,s,i,case,policy=job
    p=cfg['protocol']
    sim=Batch(cfg,a.root/cfg['source']['model'],policy)
    sim.setup(a.lib,s['common']['load_n'])
    mass,offset=case.get('mass',0.),case.get('offset',0.)
    scale,kd=case.get('body_factor',1.),case.get('damping',1.)
    if mass or offset or scale!=1.:
        m,j=sim.model,sim.base
        m.body_mass[j]=m.body_mass[j]*scale+mass
        m.body_inertia[j]*=scale
        m.body_ipos[j,1]+=offset
        mj.mj_setConst(m,mj.MjData(m))
        sim.kd*=kd
    delay,noise=case.get('delay',0),case.get('noise',0.)
    seed=case.get('seed',s['common']['seed']+i)
    if noise or delay:
        sim.net=Perturbed(sim,delay,noise,seed)
    initial=[(p['warmup_s'],tuple(np.zeros(len(p['axes']))))]
    sim.prepare(case['mu'],initial+case.get('pre',[]))
    cmd=case['cmd']
    duration=case.get('duration',p['command_s'])
    row=sim.measure(np.array(cmd),duration,case.get('exclude',p['exclude_s']))
    stop=sim.measure(np.zeros(len(cmd)),p['stop_s'],0.)
    failed=any(x['height']<p['min_height_m'] or np.degrees(x['tilt'])>p['max_tilt_deg']
               or not np.isfinite(list(x.values())).all() for x in [row,stop])
    before=case.get('pre',[(0.,(0.,)*len(cmd))])[0]
    return dict(policy=str(policy),sha=digest(policy),id=i,kind=case['kind'],mu=case['mu'],
                pre_s=before[0],pre_y=before[1][1],mass=mass,offset=offset,scale=scale,kd=kd,delay=delay,noise=noise,seed=seed,
                cx=cmd[0],cy=cmd[1],cw=cmd[2],duration=duration,**row,stop_y=stop['dy'],
                stop_x=stop['dx'],stop_peak=stop['peak'],stop_slide=stop['slide'],failed=int(failed))


def main(a):
    cfg,s=read(a.config),read(a.study)
    tasks=((cfg,a,s,i,c,k) for i,c in enumerate(jobs(cfg,s,a.sections)) for k in a.policies)
    with a.out.open('x',newline='') as f,ProcessPoolExecutor(a.workers) as pool:
        for j,row in enumerate(pool.map(run,tasks)):
            if not j:
                w=csv.DictWriter(f,fieldnames=row.keys())
                w.writeheader()
            w.writerow(row)
            f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','study','root','lib','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--policies',type=Path,nargs='+',required=True)
    p.add_argument('--sections',nargs='+',required=True)
    p.add_argument('--workers',type=int,required=True)
    main(p.parse_args())
