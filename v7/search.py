"""Seeded population optimization on measured motion and 1 kHz wheel contacts."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco as mj
import numpy as np
import onnx
import onnxruntime as ort
from gait import read
from v7.gait import build
from v6.export import params as split
from verify import Perturbed
from v6.fast import Batch


def init(args):
    global cfg,design,base,plants,opts,search,baseline
    cfg=read(args.config)
    design=read(args.gait)
    search=read(args.study)
    src=cfg['source']
    base=onnx.load(args.root/src['policy'])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=cfg['protocol']['threads']
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    plants={}
    s=search['study']
    for i,mu in enumerate(s['mu']):
        plant=Batch(cfg,args.root/src['model'],args.old)
        plant.setup(args.lib,s['load_n'])
        if 'payload' in s:
            mass,shift,kd=s['payload'][i]
            model=plant.model
            model.body_mass[plant.base]+=mass
            model.body_ipos[plant.base,1]+=shift
            mj.mj_setConst(model,mj.MjData(model))
            plant.kd*=kd
        plants[mu]=plant,plant.net


def measure(job):
    index,params,mu=job
    s=search['study']
    protocol=cfg['protocol']
    zero=(0.,)*len(protocol['axes'])
    cmd=np.zeros(len(zero))
    cmd[protocol['axes'].index(s['axis'])]=protocol['target']*s['sign']
    if 'speeds' in s:
        cmd*=s['speeds'][s['mu'].index(mu)]/protocol['target']
    warm=[(protocol['warmup_s'],zero)]
    if 'pre' in s:
        duration,velocity=s['pre'],s['start']
        if 'approach' in s:
            duration,velocity=s['approach'][s['mu'].index(mu)]
        warm.append((duration,tuple(cmd*(velocity/protocol['target']))))
    plant,baseline=plants[mu]
    plant.net=baseline
    plant.prepare(mu,warm)
    config,par=split(design,params)
    m=build(base,cfg,config,par,standalone=not s.get('full',False))
    plant.net=ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    if 'delays' in s:
        lag=s['delays'][s['mu'].index(mu)]
        if lag:
            plant.net=Perturbed(plant,lag,s.get('noise_std',0.),s['seed'])
    row=plant.measure(cmd,s['duration'],s['exclude'])
    goal=dict(vy=cmd.sum(),dy=cmd.sum()*s['duration'])
    loss=sum(abs(row[k]-goal.get(k,0.))/v for k,v in search['loss'].items())
    for name,(bound,width) in search.get('penalty',{}).items():
        loss+=max(0.,abs(row[name])-bound)/width
    if row['height']<protocol['min_height_m'] or not np.isfinite(loss):
        loss=np.inf
    return dict(index=index,mu=mu,loss=loss,**row)


def main(args):
    spec=read(args.study)
    s=spec['study']
    ga=read(args.gait)
    prior=ga['gait']|{'d_'+k:v for k,v in ga['design'].items()}|spec.get('base',{})
    if args.initial:
        prior.update(json.loads(args.initial.read_text()))
    names=list(spec['bounds'])
    start=np.array([prior[k] for k in names])
    names_saved=set(spec.get('base',{}))|set(names)
    if args.initial:
        names_saved.update(json.loads(args.initial.read_text()))
    seed={name:prior[name] for name in sorted(names_saved)}
    low,high,amp=np.array(list(spec['bounds'].values())).T
    center=start.copy()
    cov=np.eye(len(names))
    rng=np.random.default_rng(s['seed'])
    writer=None
    best=float('inf')
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(args,)) as pool,args.out.open('x',newline='') as f:
        for gen in range(s['rounds']):
            samples=rng.multivariate_normal(np.zeros(len(names)),cov,s['size'])
            points=np.clip(center+amp*samples,low,high)
            points[0]=center
            if gen:
                points[1]=champion
            if 'uniform' in s and gen==0:
                points[1:]=rng.uniform(low,high,points[1:].shape)
            group=[[] for _ in points]
            params=[seed|dict(zip(names,point)) for point in points]
            jobs=((i,t,m) for i,t in enumerate(params) for m in s['mu'])
            for r in pool.map(measure,jobs):
                group[r['index']].append(r)
            scores=[]
            for i,rows in enumerate(group):
                losses=[r['loss'] for r in rows]
                score=(1-s['risk'])*np.mean(losses)+s['risk']*max(losses)
                scores.append(score)
                for r in rows:
                    report=dict(gen=gen,score=score,**r,**{k:v for k,v in params[i].items() if np.isscalar(v)})
                    if not writer:
                        writer=csv.DictWriter(f,fieldnames=report.keys())
                        writer.writeheader()
                    writer.writerow(report)
            f.flush()
            order=np.argsort(scores)
            if scores[order[0]]<best:
                best=scores[order[0]]
                champion=points[order[0]]
                args.out.with_suffix('.json').write_text(json.dumps(params[order[0]],indent=2))
            print(gen,round(best,3),[[round(r[k],5) for k in ('vy','sd','peak','early','rate_max','shake')] for r in group[order[0]]],flush=True)
            elite=points[order[:s['keep']]]
            delta=(elite-center)/amp
            center=elite.mean(axis=0)
            update=(delta.T@delta)/len(delta)
            cov=(1-s['alpha'])*cov+s['alpha']*update*s['noise']+np.eye(len(names))*s['floor']
            cov=(cov+cov.T)/2


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','gait','study','root','out','old','lib'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--initial',type=Path)
    p.add_argument('--workers',type=int,required=True)
    main(p.parse_args())
