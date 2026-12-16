"""Replay yaw outliers, keeping the original gate and independent position-based angle."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from gait import read
from sim import steps,digest
from v7.match import load,save
from accept.robust import simulator,jobs


def trace(job):
    plan,cfg,row,tag,path=job
    s=simulator(cfg,plan,path,row)
    p=cfg['protocol']
    dt=cfg['runner']['policy_dt']
    idx=p['axes'].index(row['axis'])
    command=np.eye(len(p['axes']))[idx]*p['target']
    zero=np.zeros_like(command)
    s.prepare(row['mu'],[(p['warmup_s'],tuple(zero))])
    count=steps(row['duration'],dt)
    skip=steps(read(Path(plan['reference']))['short']['exclude'],dt)
    states=np.array([s.step(command if i<count else zero,True)[0] for i in range(count+1)])
    angle=np.unwrap(states[:,6])
    rate=states[skip:count,idx].mean()
    integrated=(angle[count]-angle[skip])/((count-skip)*dt)
    full=(angle[count]-angle[0])/(count*dt)
    data=dict(id=row['id'],sha=digest(path),dt=dt,window_s=(count-skip)*dt,command=p['target'],
              sampled=rate,net_in_window=integrated,net_entire_command=full,
              yaw_bias=row['yaw_bias'],delay=row['delay'],seed=row['seed'])
    points=[dict(id=row['id'],time=i*dt,wz=state[idx],angle=angle[i]-angle[0])
            for i,state in enumerate(states)]
    return data,points


def analyze(args):
    opts=read(args.plan)
    sha=digest(args.model)
    rows=load(args.source)
    cases={int(r['id']):r for r in rows if r['sha']==sha and r['axis']==opts['paired']['yaw_axis']
           and not int(r['passed'])}
    if not cases:
        print('No yaw outliers')
        return
    key=digest(args.design or args.model)
    tasks=[job for job in jobs(opts,args.model,key) if job[2]['id'] in cases and
           job[3]=='candidate' and job[2]['axis']==opts['paired']['yaw_axis']]
    args.out.mkdir(parents=True)
    report=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for data,values in pool.map(trace,tasks):
            identifier=data['id']
            row=cases[identifier]
            if data['sampled']!=float(row['actual']) or data['seed']!=int(row['seed']):
                raise ValueError('Replay did not reproduce the archived failure')
            save(args.out/(str(identifier)+'.csv'),values)
            report.append(data)
    save(args.out/'rates.csv',report)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ['plan','model','source','out']:
        cli.add_argument('--'+name,required=True,type=Path)
    cli.add_argument('--design',type=Path)
    cli.add_argument('--workers',type=int,required=True)
    analyze(cli.parse_args())
