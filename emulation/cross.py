"""Replay the same sensor and actuator interface with two SDK C++ builds in MuJoCo."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from subprocess import Popen, PIPE
import numpy as np
import mujoco as mj
from sim import digest
from gait import read
from v7.match import load,save
from v7.precision import SinglePrecision


def presets(study):
    cfg=read(Path(study['config']))
    risk=read(Path(study['risk']))
    lim=read(Path(risk['limits']))
    p=cfg['protocol']
    root=Path(study['model'])
    policy=digest(root/'policy.onnx')
    fixed=read(Path(risk['reference']))['short']
    default=lim['nominal']|dict(duration=fixed['duration'],exclude=fixed['exclude'],seed=0)
    for axis in p['axes']:
        yield dict(series='nominal',id=axis,axis=axis,**default)
    old=Path(study['reference'])
    for row in load(old/'results/robust/rows.csv'):
        if row['policy']!='candidate' or int(row['passed']):
            continue
        if row['sha']!=digest(old/'policy.onnx'):
            raise ValueError('Unrelated previous failure')
        values={k:type(v)(row[k]) for k,v in default.items() if k!='exclude'}
        yield dict(series='prior',axis=row['axis'],id=row['id'],**(default|values))
    anchor=read(Path(study['probe']))['diagnostic']['anchor']
    lo,hi=lim['verification']['ratio']
    for name in ['bench','challenge','fresh-load']:
        for row in load(root/'results'/(name+'.csv')):
            if row['sha']!=policy or float(row['cy'])!=p['target']:
                continue
            if name=='bench':
                if int(row['id'])!=anchor:
                    continue
            elif lo<=float(row['vy'])/p['target']<=hi:
                continue
            if any(float(row[k]) for k in ['pre_s','cx','cw']):
                raise ValueError('Expected a single-axis command from rest')
            values={k:float(row[k]) for k in ['mu','mass','offset','kd','duration','noise']}
            values.update(inertia_scale=float(row['scale']),delay=int(row['delay']),
                          seed=int(row['seed']),exclude=p['exclude_s'])
            yield dict(series=name,axis=study['side_axis'],id=row['id'],**(default|values))


    for series in study.get('additional_start', []):
        for axis in p['axes']:
            yield dict(series=series, id=axis, axis=axis, **default)


def cases(study):
    risk=read(Path(study['risk']))
    for original in presets(study):
        yield original
    for original in presets(study):
        if original['series'] not in study['delay_studies']:
            continue
        for ticks in risk['extended']['delay']:
            if ticks!=original['delay']:
                name=original['series'] + '-lag' + str(ticks)
                yield original | dict(series=name, delay=ticks)


def gap(sim):
    model=sim.model
    geoms=[i for i in range(model.ngeom)
           if model.geom_bodyid[i] in sim.wheel_ids and model.geom_contype[i]]
    if len(geoms)!=len(sim.wheel_ids):
        raise ValueError('Unexpected contact geometries')
    return min(mj.mj_geomDistance(model,sim.d,sim.floor,i,model.stat.extent,None) for i in geoms)


class PairedLoop(SinglePrecision):
    def reset(self,mu):
        super().reset(mu)
        if self.case['series']=='touch':
            self.d.qpos[2]-=gap(self)
        elif self.case['series']=='short_height':
            self.d.qpos[2]=self.short_height
        else:
            return
        mj.mj_forward(self.model,self.d)

    def configure(self,study,case,pipe):
        self.pipe=pipe
        self.transmission=np.asarray(read(Path(study['adapter']))['command']['scale'])
        self.case=case
        self.queue=deque(maxlen=1+case['delay'])
        self.rng=np.random.default_rng(case['seed'])
        self.turn=self.p['axes'].index(read(Path(study['risk']))['paired']['yaw_axis'])
        self.short_height=read(Path(read(Path(study['risk']))['reference']))['short']['height']
        self.channels=study['signals']
        m,b=self.model,self.base
        m.body_mass[b]=m.body_mass[b]*case['inertia_scale']+case['mass']
        m.body_inertia[b]*=case['inertia_scale']
        m.body_ipos[b,1]+=case['offset']
        mj.mj_setConst(m,mj.MjData(m))

    def signals(self,cmd,rot):
        d=self.d
        omega=d.qvel[3:6].copy()
        omega+=self.rng.normal(size=omega.shape)*self.case['noise']
        omega[self.turn]+=self.case['yaw_bias']
        self.queue.append(np.concatenate((omega,rot.ravel(),d.qpos[self.q],d.qvel[self.v])))
        record=np.concatenate((cmd/self.transmission,self.queue[0]))
        self.pipe.stdin.write(' '.join(map(str,record))+'\n')
        self.pipe.stdin.flush()
        answer=self.pipe.stdout.readline()
        out=np.fromstring(answer,sep=' ',dtype=np.float32)
        if out.size!=len(self.channels)*len(self.q) or not np.isfinite(out).all():
            raise RuntimeError('Invalid SDK result')
        signals=out.reshape(len(self.channels),-1)
        for key in ['kp','kd']:
            signals[self.channels.index(key)]*=self.case[key]
        return signals


def paths(study):
    cfg=read(Path(study['config']))
    factory=Path(study['original'])/cfg['source']['policy']
    controller=Path(study['model'])/'policy.onnx'
    proof=json.loads((controller.parent/'results/screen.json').read_text())
    if digest(factory)!=cfg['source']['sha256'] or digest(controller)!=proof['sha']:
        raise ValueError('Controller identity changed')
    return {'candidate':controller,'factory':factory}


def compute(task):
    args,study,case,name,policy,arch,runner=task
    cfg=read(Path(study['config']))
    cfg['protocol'].update(command_s=case['duration'],exclude_s=case['exclude'])
    p=cfg['protocol']
    axis=p['axes'].index(case['axis'])
    cmd=p['target']*np.eye(len(p['axes']))[axis]
    sim=PairedLoop(cfg,args.sdk/cfg['source']['model'],policy)
    with Popen([str(runner.resolve()),str(policy.resolve())],stdin=PIPE,stdout=PIPE,text=True) as pipe:
        sim.configure(study,case,pipe)
        data=sim.episode(case['mu'],cmd)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError('Abnormal SDK exit')
    label=case['series']+'-'+case['id']+'-'+name+'-'+arch
    with (args.out/(label+'.npz')).open('xb') as f:
        np.savez_compressed(f,command=data[0],signals=data[1],motion=data[2],pose=data[3],
                            torque_sq=data[4],sha=digest(policy))
    print(label,flush=True)
    return label


def suite(args):
    study=read(args.study)
    cfg=read(Path(study['config']))
    if digest(args.sdk/study['lib'])!=study['arm_ort_sha256']:
        raise ValueError('Unknown AArch64 ONNX Runtime')
    if digest(args.sdk/study['native_lib'])!=study['x86_ort_sha256']:
        raise ValueError('Unknown x86 ONNX Runtime')
    if os.getenv('ARM_CPU')!=study['cpu']:
        raise ValueError('Unexpected CPU profile')
    if digest(args.sdk/cfg['source']['policy'])!=digest(paths(study)['candidate']):
        raise ValueError('Staged policy mismatch')
    items=list(cases(study))
    args.out.mkdir(parents=True)
    save(args.out/'design.csv',items)
    platforms={'arm64':Path(study['guest']),'x86':args.native}
    tasks=[(args,study,case,role,model,arch,runner) for case in items
           for role,model in paths(study).items() for arch,runner in platforms.items()]
    with ProcessPoolExecutor(args.workers) as pool:
        labels=list(pool.map(compute,tasks))
    if len(set(labels))!=len(tasks):
        raise ValueError('Incomplete traces')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('study','out','sdk','native'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    suite(cli.parse_args())
