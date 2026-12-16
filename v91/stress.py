"""Paired flat-ground sensitivity and out-of-sample runs. No hardware commands."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco as mj
import numpy as np
from gait import read
from sim import digest,steps
from verify import Perturbed
from v6.fast import Batch


class Biased:
    def __init__(self,sim,rate):
        self.net=sim.net
        self.channel=sim.p['axes'].index('Yaw')
        self.offset=rate*sim.r['omega_scale']
        self.name=sim.r['input']

    def run(self,names,feed):
        obs=feed[self.name].copy()
        obs[:,self.channel]+=self.offset
        return self.net.run(names,{self.name:obs})


def conditions(study,frozen):
    opt=study['verification']
    defaults=study['nominal']
    rng=np.random.default_rng(int(digest(frozen),16))
    for command in opt['commands']:
        yield command,'nominal',defaults,0
        for field,values in study['single'].items():
            for x in values:
                yield command,field,defaults|{field:x},0
        for j in range(opt['repeats']):
            # Counterbalance the three delays, with new noise and mechanical factors.
            env=study['combined']
            data={k:float(rng.uniform(*v)) for k,v in env.items() if k!='delay'}
            data['delay']=env['delay'][j%len(env['delay'])]
            yield command,'combined',defaults|data,int(rng.integers(opt['noise_limit']))


def run(job):
    a,i,model,condition=job
    cmd,kind,e,seed=condition
    cfg=read(a.config)
    s=Batch(cfg,a.root/cfg['source']['model'],model)
    s.setup(a.lib,read(a.bench)['common']['load_n'])
    p=s.p
    b,m=s.base,s.model
    scale=e['inertia_scale']
    if e['mass'] or scale!=1 or e['offset']:
        m.body_mass[b]=m.body_mass[b]*scale+e['mass']
        m.body_ipos[b,1]+=e['offset']
        m.body_inertia[b]*=scale
        mj.mj_setConst(m,mj.MjData(m))
    s.kp*=e['kp']
    s.kd*=e['kd']
    if e['yaw_bias']:
        s.net=Biased(s,e['yaw_bias'])
    if e['delay'] or e['noise']:
        s.net=Perturbed(s,e['delay'],e['noise'],seed)
    zero=np.zeros(len(p['axes']))
    dt=s.r['policy_dt']
    s.prepare(e['mu'],[(p['warmup_s'],tuple(zero))])
    command=zero.copy()
    command[p['axes'].index('Y')]=cmd
    count=steps(p['command_s'],dt)
    if kind=='phase':
        import json
        rate=json.loads(a.params.read_text())['rate']
        samples=read(a.phase)['phase']['samples']
        count-=round((i%samples)/(samples*rate*dt))
    skip=steps(p['exclude_s'],dt)
    data,stats=map(np.array,zip(*(s.step(command,True) for _ in range(count))))
    stopped,brake=map(np.array,zip(*(s.step(zero,True) for _ in range(steps(p['stop_s'],dt)))))
    all_rows=np.vstack((data,stopped))
    if not all(np.isfinite(x).all() for x in (all_rows,stats,brake)):
        raise ValueError(f'Non-finite state in {model}, case {i}')
    vy=data[skip:,1].mean()
    travel=stopped[0,4]-data[0,4]
    yaw=np.degrees(np.abs(np.unwrap(all_rows[:,6])-data[0,6]))
    height=all_rows[:,5].min()
    tilt=np.degrees(np.arccos(np.clip(all_rows[:,7].min(),-1.,1.)))
    n=s.nw
    slide=stats[:,:n].sum(0).max()
    torque=stats[:,3*n:]
    tau2=torque.sum()*dt
    rms=np.sqrt(torque.mean(0))
    label=m.actuator(int(rms.argmax())).name
    failed=height<p['min_height_m'] or tilt>p['max_tilt_deg']
    lim=read(a.study)['verification']
    lo,hi=lim['ratio']
    passed=lo<=vy/cmd<=hi and max(yaw[:count])<=lim['max_yaw_deg'] and not failed
    out=dict(id=i,policy=str(model),sha=digest(model),kind=kind,cy=cmd,**e,seed=seed,
             vy=vy,error=vy-cmd,abs_error=abs(vy-cmd),vx=data[skip:,0].mean(),progress=travel,
             yaw_deg=max(yaw[:count]),full_yaw_deg=max(yaw),tilt_deg=tilt,min_height=height,
             impact=stats[:,n:2*n].max(),brake_peak=brake[:,n:2*n].max(),
             slide=slide,force_slip=stats[:,2*n:3*n].sum()/p['command_s'],
             peak_rms=rms.max(),joint=label,tau2=tau2,
             tau2_m=tau2/travel if travel>0 else '',slide_m=slide/travel if travel>0 else '',
             stop_dy=stopped[-1,4]-stopped[0,4],failed=int(failed),passed=int(passed))
    out.update({'rms_'+m.actuator(k).name:value for k,value in enumerate(rms)})
    if hasattr(a,'mode'):
        out.update(move_s=dt*count,stop_max_dy=np.abs(stopped[:,4]-stopped[0,4]).max(),
                   stop_reverse=max(0.,-stopped[:,1].min()),stop_end=stopped[-1,1])
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('config','study','root','lib','bench','parent','candidate','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--workers',required=True,type=int)
    a=cli.parse_args()
    tasks=((a,i,model,case) for i,case in enumerate(conditions(read(a.study),a.candidate))
           for model in (a.parent,a.candidate))
    with a.out.open('x',newline='') as stream,ProcessPoolExecutor(a.workers) as pool:
        for j,row in enumerate(pool.map(run,tasks)):
            if not j:
                writer=csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
