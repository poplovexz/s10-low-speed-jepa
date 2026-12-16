"""Direct playback with per-control-step wheel contacts, phase, and torque data."""
from pathlib import Path
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from gait import read
from v6.export import params
from v6.fast import Batch
from verify import Perturbed
from sim import steps,digest
from v7.match import load,save

def start(cfg,args,case):
    r,p=cfg['runner'],cfg['protocol']
    sim=Batch(cfg,args.root/cfg['source']['model'],args.model)
    sim.setup(args.lib,read(args.bench)['common']['load_n'])
    m,j=sim.model,sim.base
    if case.get("mass") or case.get("offset"):
        m.body_mass[j]+=float(case['mass'])
        m.body_ipos[j,1]+=float(case['offset'])
        mj.mj_setConst(m,mj.MjData(m))
    if case.get('noise') or case.get('delay'):
        sim.net=Perturbed(sim,int(case['delay']),float(case['noise']),int(case['seed']))
    sim.prepare(float(case['mu']),[(p['warmup_s'],tuple(np.zeros(len(p['axes']))))])
    return sim

def record(job):
    args,case,name,segments=job
    cfg=read(args.config)
    sim=start(cfg,args,case)
    r,p=cfg['runner'],cfg['protocol']
    dt=r['policy_dt']
    design,par=params(read(args.gait),json.loads(args.params.read_text()))
    a,b=map(np.asarray,(design['front'],design['side']))
    k=len(r['limb'])
    n=len(a)
    rest=np.asarray(r['nominal'])[:,:k]
    scale=np.array(r['action_scale'])[:k]
    rows=[]
    poses=[]
    for section,t,begin,end in segments:
        for cmd in np.linspace(begin,end,steps(t,dt),endpoint=False):
            poses.append(sim.d.qpos.copy())
            row,stats=sim.step(cmd,True)
            x=rest+sim.prev[:n*k].reshape(n,k)*scale
            knee=x[:,r['limb'].index('knee')]
            arc=x[:,r['limb'].index('hipy')]+knee/2
            trim=arc@a/n/design['tracking']['memory_scale']
            yaw=arc@b/n/par['heading_bias']
            amp=par['lift']+np.clip((trim-par['clearance_from'])*par['clearance_gain'],0,par['clearance_cap'])
            phase=np.arctan2(arc@(a*b)/par['arc'],-knee@b/amp)
            rec=dict(t=len(rows)*dt,section=section,cx=cmd[0],cy=cmd[1],cw=cmd[2],
                     vx=row[0],vy=row[1],wz=row[2],x=row[3],y=row[4],z=row[5],
                     yaw=row[6],roll=row[10],tilt=np.arccos(np.clip(row[7],-1,1)),
                     trim=trim,heading=yaw,phase=phase)
            rec.update({'normal_'+leg:stats[n+i] for i,leg in enumerate(r['legs'])})
            rec.update({'tau2_'+sim.model.actuator(i).name:val for i,val in enumerate(stats[3*n:])})
            rows.append(rec)
    save(args.out/(name+'.csv'),rows)
    np.savez_compressed(args.out/(name+'.npz'),qpos=poses,dt=dt,sha=digest(args.model),case=json.dumps(case))
    return name

def jobs(args):
    cfg=read(args.config)
    study=read(args.protocol)
    zero=np.zeros(len(cfg['protocol']['axes']))
    if 'payload' in study:
        s=study['payload']
        for entry in load(args.cases):
            if int(entry['id']) in s['ids'] and int(entry['seed']) in s['seeds']:
                move=[float(entry[t]) for t in ('cx','cy','cw')]
                segments=[('move',float(entry['duration']),move,move),
                          ('stop',cfg['protocol']['stop_s'],zero,zero)]
                yield args,entry,'load-'+entry['id']+'-'+entry['seed'],segments
    for key,route in study.get('routes',{}).items():
        segments=[]
        for tag,t,begin,end in route['segments']:
            segments.append((tag,t,begin,end))
        yield args,dict(mu=route.get('mu',cfg['protocol']['nominal_mu'])),key,segments

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('config','model','root','lib','gait','params','bench','cases','protocol','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    a=cli.parse_args()
    a.out.mkdir()
    with ProcessPoolExecutor(a.workers) as pool:
        print(list(pool.map(record,jobs(a))))
