"""Independent MuJoCo replay using the test settings reported by 375 and 394."""
import argparse
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from gait import read
from sim import FlatSim,steps,digest
from v7.reference import create,History


def perturb(sim,cfg):
    m,b=sim.model,sim.base
    rng=np.random.default_rng(cfg['seed'])
    geom=(m.geom_contype!=0)|(m.geom_conaffinity!=0)
    m.geom_friction[geom,0]=rng.uniform(*cfg['friction'],size=geom.sum())
    factor=rng.uniform(*cfg['mass_scale'],size=m.nbody)
    m.body_mass[:]*=factor
    m.body_inertia[:]*=factor[:,None]
    m.body_mass[b]+=rng.uniform(*cfg['extra_mass'])+cfg['mass']
    m.body_ipos[b]+=cfg['offset']
    spread=cfg['position']
    m.body_ipos[1:]+=rng.uniform(-spread,spread,size=m.body_ipos[1:].shape)
    for gain in (sim.kp,sim.kd):
        gain*=rng.uniform(*cfg['gain'],size=m.nu)[sim.inv]
    force=rng.uniform(*cfg['gain'],size=m.nu)[sim.inv]
    shift=rng.uniform(-spread,spread,size=m.nu)[sim.inv]
    noise_rng=np.random.default_rng(cfg['seed']+cfg['noise_offset'])
    return force,shift,noise_rng


def measure(job):
    cfg,spec,root,mode,version,path,axis=job
    short=mode=='short'
    settings=spec['short' if short else 'long']
    extra=spec['load']
    sim=create(FlatSim,cfg,root/cfg["source"]["model"],path,root,spec)
    r,p,m=sim.r,sim.p,sim.model
    d=mj.MjData(m)
    dt=r['sim_dt']
    warm=steps(settings['warm'],dt)
    total=warm+steps(settings['duration'],dt)
    valid=warm+steps(settings['exclude'],dt)
    if not short:
        limit=np.tile(settings['limits'],len(r['legs']))
        speed=np.tile(settings['speed_limits'],len(r['legs']))
    random_contact=mode in ('load','no_noise','clean_gravity','unit_gravity')
    if random_contact:
        force,shift,rng=perturb(sim,extra)
    else:
        force,shift=1.,0.
        rng=np.random.default_rng(extra['seed']+extra['noise_offset'])
        if mode=='payload_only':
            m.body_mass[sim.base]+=extra['mass']
            m.body_ipos[sim.base]+=extra['offset']
    nominal=sim.rest.astype(np.float32 if short else np.float64)
    scale=sim.scale.astype(nominal.dtype)
    d.qpos[2]=settings['height']
    d.qpos[sim.q]=nominal
    mj.mj_forward(m,d)
    target=np.eye(len(p['axes']))[axis]*p['target']
    prev=np.zeros(m.nu,dtype=np.float32)
    rotation=np.empty(9)
    cmd=np.zeros_like(target)
    samples=[]
    height=np.inf
    for i in range(total):
        update=i%sim.decimation==0
        if update:
            if short:
                for op in (mj.mj_kinematics,mj.mj_comPos,mj.mj_comVel,mj.mj_sensorPos,mj.mj_sensorVel):
                    op(m,d)
                mj.mju_quat2Mat(rotation,d.sensordata[:4])
            else:
                mj.mju_quat2Mat(rotation,d.qpos[3:7])
            if i==warm:
                cmd=target
            q=d.qpos[sim.q].astype(nominal.dtype)-nominal
            q[sim.wheel]=0
            obs=np.concatenate((d.sensordata[-3:]*r['omega_scale'],-rotation[-3:],cmd,q[sim.perm],
                                d.qvel[sim.v][sim.perm]*r['speed_scale'],prev)).astype(np.float32)
            if mode in ('load','clean_gravity','unit_gravity','gravity_only'):
                axes=len(target)
                for sl,amp in zip((slice(0,axes),slice(axes,2*axes),slice(3*axes,3*axes+(~sim.wheel).sum()),
                                   slice(3*axes+m.nu,3*axes+2*m.nu)),extra['noise']):
                    noise=rng.uniform(-amp,amp,size=len(obs[sl]))
                    if mode=='clean_gravity' and sl.start==axes:
                        continue
                    if mode=='gravity_only' and sl.start!=axes:
                        continue
                    obs[sl]+=noise
                if mode=='unit_gravity':
                    obs[axes:2*axes]/=np.linalg.norm(obs[axes:2*axes])
            if isinstance(sim.net,History):
                prev=sim.net.act(obs,rotation.reshape(3,3),d.ctrl,i*dt)
            else:
                prev=sim.net.run([r['output']],{r['input']:obs[None]})[0][0]
            ramp=1. if short else np.clip((i*dt-settings['ramp_start'])/(settings['warm']-settings['ramp_start']),0,1)
            goal=nominal+prev[sim.inv]*ramp*scale
            vel=np.where(sim.wheel,goal,0.)
        dq=d.qvel[sim.v]
        effort=sim.kp*(goal-d.qpos[sim.q]-shift)+sim.kd*(vel-dq)
        if not short:
            baseline=limit/settings['saturation_factor']
            lo=np.maximum(-limit,np.minimum(0,baseline*(-1.-dq/speed)))
            hi=np.minimum(limit,np.maximum(0,baseline*(1.-dq/speed)))
            effort=np.clip(effort,lo,hi)
        d.ctrl[:]=effort*force
        if random_contact:
            in_push=extra['push_t']<=i*dt<extra['push_t']+extra['push_length']
            d.xfrc_applied[sim.base,1]=extra['push_y'] if in_push else 0.
        mj.mj_step(m,d)
        if i>=warm:
            height=min(height,d.qpos[2])
        if i>=valid and (short or update):
            if short:
                mj.mju_quat2Mat(rotation,d.qpos[3:7])
            vx,vy,_=rotation.reshape(3,3).T@d.qvel[:3]
            samples.append((vx,vy,d.qvel[5] if short else d.sensordata[-1]))
    values=np.asarray(samples)
    if not np.isfinite(values).all():
        raise ValueError(version)
    return dict(mode=mode,seed=extra['seed'],policy=version,sha=digest(path),axis=p['axes'][axis],n=len(samples),target=p['target'],
                mean=values[:,axis].mean(),sd=values[:,axis].std(),wz_sd=values[:,2].std(),min_height=height)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('root','spec','config','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    cli.add_argument('--policies',nargs='+',required=True,type=Path)
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--modes',nargs='+')
    cli.add_argument('--axes',nargs='+')
    cli.add_argument('--fresh',action='store_true')
    a=cli.parse_args()
    settings,cfg=read(a.spec),read(a.config)
    policies={str(v):v for v in a.policies}
    peer=settings['peer']
    for name,path in policies.items():
        if path.parent.name==peer['label'] and digest(path)!=peer['sha']:
            raise ValueError('Different peer checkpoint')
    axes=cfg['protocol']['axes']
    group=settings['fresh' if a.fresh else 'check']
    sample=a.check or a.fresh
    seeds=group['seeds'] if sample else [settings['load']['seed']]
    modes=a.modes or (group['modes'] if sample else ['short','long','load'])
    selected=a.axes or ([group['axis']] if sample else axes)
    if not set(modes)<=set(settings['check']['modes'])|{'short','long'}:
        raise ValueError('Unknown test mode')
    jobs=[(cfg,settings|dict(load=settings['load']|dict(seed=seed)),a.root,mode,k,path,axes.index(key))
          for seed in seeds for mode in modes for k,path in policies.items() for key in selected]
    with ProcessPoolExecutor(a.workers) as pool, a.out.open('x',newline='') as stream:
        for j,row in enumerate(pool.map(measure,jobs)):
            if not j:
                writer=csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
