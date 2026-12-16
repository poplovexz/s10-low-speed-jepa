"""Offline runs for locked weights with paired uncertainty, duration and stop records."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import mujoco as mj
import numpy as np

from sim import digest,steps
from gait import read
from verify import Perturbed
from v6.fast import Batch
from v7.match import load,save
from v91.stress import Biased


def design(plan,key):
    settings=read(Path(plan['limits']))
    bounds=plan['extended']
    nominal=settings['nominal']
    duration=read(Path(plan['reference']))['short']['duration']
    opt=plan['paired']
    rng=np.random.default_rng(int(key,16))
    for j in range(opt['per_delay']):
        for delay in bounds['delay']:
            row={k:float(rng.uniform(*v)) for k,v in bounds.items() if k!='delay'}
            seed=int(rng.integers(settings['verification']['noise_limit']))
            yield 'mixed',duration,seed,nominal|row|{'delay':delay}
    for special in plan['duration']:
        env=nominal|special
        yield env.pop('name'),opt['long_s'],0,env


def jobs(plan,model,key):
    cfg=read(Path(plan['config']))
    stock=Path(plan['root'])/cfg['source']['policy']
    if digest(stock)!=cfg['source']['sha256']:
        raise ValueError('Unrecognized factory policy')
    for i,(kind,duration,seed,env) in enumerate(design(plan,key)):
        for axis in cfg['protocol']['axes']:
            for tag,path in [('candidate',model),('factory',stock)]:
                row=dict(id=i,profile=kind,axis=axis,seed=seed,duration=duration,**env)
                yield plan,cfg,row,tag,path


def simulator(cfg,plan,path,env):
    s=Batch(cfg,Path(plan['root'])/cfg['source']['model'],path)
    s.setup(Path(plan['physics']),read(Path(plan['bench']))['common']['load_n'])
    m,b=s.model,s.base
    scale=env['inertia_scale']
    m.body_mass[b]=m.body_mass[b]*scale+env['mass']
    m.body_inertia[b]*=scale
    m.body_ipos[b,1]+=env['offset']
    mj.mj_setConst(m,mj.MjData(m))
    s.kp*=env['kp']
    s.kd*=env['kd']
    if env['yaw_bias']:
        s.net=Biased(s,env['yaw_bias'])
    if env['delay'] or env['noise']:
        s.net=Perturbed(s,env['delay'],env['noise'],env['seed'])
    return s


def run(job):
    plan,cfg,row,tag,path=job
    s=simulator(cfg,plan,path,row)
    p=cfg['protocol']
    dt=cfg['runner']['policy_dt']
    safe=read(Path(plan['limits']))['verification']
    turning=row['axis']==plan['paired']['yaw_axis']
    pos=p['axes'].index(row['axis'])
    cmd=np.eye(len(p['axes']))[pos]*p['target']
    zero=np.zeros_like(cmd)
    s.prepare(row['mu'],[(p['warmup_s'],tuple(zero))])
    count=steps(row['duration'],dt)
    skip=steps(read(Path(plan['reference']))['short']['exclude'],dt)
    stop=steps(p['stop_s'],dt)
    states,forces=map(np.array,zip(*(s.step(cmd if i<count else zero,True) for i in range(count+stop))))
    motion=states[skip:count]
    value=motion[:,pos].mean()
    heading=np.unwrap(states[:,6])-states[0,6]
    peak=np.degrees(abs(heading[:count]).max())
    rotation=np.degrees(np.abs(heading[count:]-heading[count]).max())
    shift=states[:,3:5]-states[0,3:5]
    drift=np.linalg.norm(shift[:count],axis=1).max()
    tilt=np.degrees(np.arccos(states[:,7].min().clip(-1.,1.)))
    height=states[:,5].min()
    finite=np.isfinite(states).all() and np.isfinite(forces).all()
    failed=not finite or height<p['min_height_m'] or tilt>p['max_tilt_deg']
    valid=safe['ratio'][0]<=value/p['target']<=safe['ratio'][1]
    heading_ok=turning or peak<=safe['max_yaw_deg']
    goal=heading[count] if turning else shift[count,pos]
    ratio=goal/(p['target']*row['duration'])
    n=s.nw
    stats=forces[:count]
    squared=stats[:,3*n:].mean(0)
    torque={s.model.actuator(i).name:t for i,t in enumerate(squared)}
    return dict(**row,policy=tag,sha=digest(path),cmd=p['target'],actual=value,
        err=value-p['target'],signed_progress=goal,progress_ratio=ratio,drift_m=drift,
        vx=motion[:,0].mean(),vy=motion[:,1].mean(),wz=motion[:,2].mean(),
        yaw_peak_deg=peak,stop_turn_deg=rotation,tilt=tilt,height=height,
        impact=stats[:,n:2*n].max(),brake=forces[count:,n:2*n].max(),
        torque_integral=sum(squared)*row['duration'],velocity_ok=int(valid),
        direction_ok=int(value>0 and goal>0),heading_ok=int(heading_ok),
        nonfinite=int(not finite),failed=int(failed),
        passed=int(valid and heading_ok and not failed and goal>0),
        **{'rms_'+k:np.sqrt(t) for k,t in torque.items()})


def audit(plan,model,key,folder):
    rows=load(folder/'rows.csv')
    checks=list(jobs(plan,model,key))
    if len(rows)!=len(checks):
        raise ValueError('Incomplete paired runs')
    for row,(_,cfg,expected,tag,path) in zip(rows,checks):
        match=(row['policy']==tag and row['sha']==digest(path) and
               all(row[k]==str(v) for k,v in expected.items()))
        if not match:
            raise ValueError('Mismatched environment or policy')
    pairs=[]
    for it in range(0,len(rows),2):
        a,b=rows[it:it+2]
        keys=[k for k in a if k.startswith('rms_')]
        ratios={k:float(a[k])/float(b[k]) for k in keys}
        higher=[k for k,v in ratios.items() if v>1]
        pairs.append(dict(id=a['id'],axis=a['axis'],profile=a['profile'],passed=int(a['passed']),
                  actual=float(a['actual']),base=float(b['actual']),over=len(higher),count=len(keys),
                  worst=max(ratios,key=ratios.get),max_ratio=max(ratios.values()),
                  work_ratio=float(a['torque_integral'])/float(b['torque_integral']),
                  force_delta=float(a['impact'])-float(b['impact'])))
    save(folder/'pairs.csv',pairs)
    summary=[]
    for group in ['mixed','duration']:
        for axis in cfg['protocol']['axes']:
            def pick(r):
                return (r['profile']=='mixed')==(group=='mixed') and r['axis']==axis
            chosen=[r for r in rows if r['policy']=='candidate' and pick(r)]
            matches=[r for r in pairs if pick(r)]
            speeds=[r['actual'] for r in matches]
            def total(k):
                return sum(int(r[k]) for r in chosen)
            desc=dict(group=group,axis=axis,n=len(chosen),passed=total('passed'),
                   correct=total('direction_ok'),failed=total('failed'),nonfinite=total('nonfinite'),
                   minimum=min(speeds),maximum=max(speeds),
                   mean_error=float(np.mean(speeds)-cfg['protocol']['target']),
                   over=sum(r['over'] for r in matches),joints=sum(r['count'] for r in matches),
                   worst_work=max(r['work_ratio'] for r in matches),
                   missed=[int(r['id']) for r in chosen if not int(r['passed'])])
            summary.append(desc)
    evidence=dict(sha=digest(model),key=key,checks=summary)
    with (folder/'summary.json').open('x') as f:
        json.dump(evidence,f,indent=2,allow_nan=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ['model','plan','out']:
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--design',type=Path)
    cli.add_argument('--workers',type=int,required=True)
    args=cli.parse_args()
    plan=read(args.plan)
    key=digest(args.design or args.model)
    args.out.mkdir(parents=True)
    with (args.out/'rows.csv').open('x',newline='') as stream,ProcessPoolExecutor(args.workers) as pool:
        for i,row in enumerate(pool.map(run,jobs(plan,args.model,key))):
            if not i:
                writer=csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
    audit(plan,args.model,key,args.out)
