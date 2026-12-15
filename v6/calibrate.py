"""Refit positive lateral velocity estimation with a frozen stride in randomized scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import mujoco as mj
import numpy as np
import onnx
import onnxruntime as ort
from fit_speed import parameters,metrics
from gait import read
from sim import steps
from v6.fast import Batch
from v6.gait6 import build
from v6.export import params
from verify import Perturbed


def collect(job):
    a,idx=job
    cfg,s=read(a.config),read(a.study)['sample']
    p=cfg['protocol']
    src=cfg['source']
    rng=np.random.default_rng(s['seed']+idx)
    def draw(key):
        return rng.uniform(*s[key])
    sim=Batch(cfg,a.root/src['model'],a.old)
    sim.setup(a.lib,s['load_n'])
    m,b=sim.model,sim.base
    mass=0. if rng.random()<s['no_mass'] else draw('mass')
    factor=draw('factor')
    m.body_mass[b]=m.body_mass[b]*factor+mass
    m.body_inertia[b]*=factor
    m.body_ipos[b,1]+=draw('offset')
    mj.mj_setConst(m,mj.MjData(m))
    sim.kd*=draw('damping')
    zero=tuple(np.zeros(len(p['axes'])))
    sim.prepare(draw('mu'),[(p['warmup_s'],zero)])
    design,par=params(read(a.gait),json.loads(a.params.read_text()))
    weights=design.pop('tracking')['weights']
    par['stride']+=draw('stride')
    net=build(onnx.load(a.root/src['policy']),cfg,design,par,standalone=True)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=p['threads']
    sim.net=ort.InferenceSession(net.SerializeToString(),opt,providers=['CPUExecutionProvider'])
    seen=[]
    orig=sim.net.run
    def capture(names,feed):
        seen.append(feed[sim.r['input']][0,weights['channels']])
        return orig(names,feed)
    sim.net.run=capture
    sim.net=Perturbed(sim,s['delays'][idx%len(s['delays'])],s['noise'],s['seed']+idx)
    cmd=np.array(zero)
    axis=p['axes'].index('Y')
    cmd[axis]=draw('speed')
    dt=sim.r['policy_dt']
    start,n=steps(s['exclude'],dt),steps(s['duration'],dt)
    y=[sim.step(cmd,True)[0][axis] for _ in range(n)]
    return np.array(seen[start:]),np.asarray(y[start:])


def fit(a):
    study=read(a.study)
    spec=study['fit']
    if not a.data.exists():
        jobs=((a,i) for i in range(study['sample']['trials']))
        with ProcessPoolExecutor(a.workers) as pool:
            x,y=map(np.array,zip(*pool.map(collect,jobs)))
        with a.data.open('xb') as f:
            np.savez_compressed(f,x=x,y=y)
    sample=np.load(a.data)
    x,y=sample['x'].astype(float),sample['y']
    x=np.concatenate([x,x*x,np.abs(x)],axis=-1)
    val=np.arange(len(x))%spec['folds']==0
    coeffs=parameters(x[~val],y[~val],spec)
    print(metrics(x[val],y[val],coeffs))
    w,b=parameters(x,y,spec)
    weights=read(a.gait)['design']['tracking']['weights']
    weights['positive']=dict(weight=w.tolist(),bias=b)
    settings=json.loads(a.params.read_text())
    settings['t_weights']=weights
    with a.out.open('x') as f:
        json.dump(settings,f,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','config','study','gait','lib','params','old','data','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,required=True)
    fit(p.parse_args())
