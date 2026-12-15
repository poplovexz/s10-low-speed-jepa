"""Optional evaluation-only adapter for the public history-based comparison policy."""
import argparse
import csv
import importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from gait import read
from sim import digest
from v6.fast import Batch
from v6 import bench,terrain


class History:
    def __init__(self,sim,model,spec):
        source=model.parent/spec['module']
        if digest(source)!=spec['bridge_sha'] or digest(model)!=spec['sha']:
            raise ValueError('Unverified comparison adapter or model')
        ref=importlib.util.spec_from_file_location('reference_bridge',source)
        module=importlib.util.module_from_spec(ref)
        ref.loader.exec_module(module)
        self.actor=module.PhaseOnnxBridge(model,dt=sim.r['policy_dt'])
        self.sim=sim

    def act(self,x,rotation,torque,t):
        self.actor.set_orientation(rotation)
        self.actor.set_torques(torque[self.sim.perm])
        return self.actor(x,t)

    def run(self,names,feed):
        s=self.sim
        action=self.act(feed[s.r['input']][0],s.d.xmat[s.base].reshape(3,3),
                        s.d.ctrl,s.tick*s.r['policy_dt'])
        return [action[None]]


def create(cls,cfg,xml,policy,root,settings):
    spec=settings['history']
    history=digest(policy)==spec['sha']
    sim=cls(cfg,xml,root/cfg['source']['policy'] if history else policy)
    if history:
        sim.net=History(sim,policy,spec)
    return sim


def init(a):
    settings=read(a.spec)
    def construct(cfg,xml,policy):
        return create(Batch,cfg,xml,policy,a.root,settings)
    bench.Batch=terrain.Batch=construct


def main(a):
    cfg,s=read(a.config),read(a.study)
    if a.sections:
        tasks=((cfg,a,s,i,c,k) for i,c in enumerate(bench.jobs(cfg,s,a.sections)) for k in a.policies)
        evaluate=bench.run
    else:
        s['contact']=read(a.audit)['contact']
        tasks=((a,cfg,s,c,k) for c in terrain.courses(cfg,s) for k in a.policies)
        evaluate=terrain.run
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a,)) as pool,a.out.open('x',newline='') as f:
        for i,row in enumerate(pool.map(evaluate,tasks)):
            if not i:
                w=csv.DictWriter(f,fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('config','root','study','audit','lib','out','spec'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--policies',type=Path,nargs='+',required=True)
    p.add_argument('--sections',nargs='+')
    p.add_argument('--workers',type=int,required=True)
    main(p.parse_args())
