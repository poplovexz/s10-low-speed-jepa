"""Counterbalance sensor delays for each drawn environment and audit raw measurements."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from gait import read
from sim import digest
from v7.match import load,save
from accept.robust import jobs,run


def turns(plan,model,key):
    for p,c,r,tag,path in jobs(plan,model,key):
        if r['axis']==plan['paired']['yaw_axis'] and r['profile']=='mixed' and tag=='candidate':
            for lag in plan['extended']['delay']:
                yield p,c,r|{'delay':lag},tag,path


def generate(plan,key,models,profiles):
    for path in models:
        for p,c,r,tag,m in turns(plan,path,key):
            for mode in profiles:
                params=c['protocol'].copy()
                runner=c['runner']
                if mode=='post_ramp':
                    params['warmup_s']=runner['ramp_steps']*runner['policy_dt']
                elif mode!='standard':
                    raise ValueError('Unknown warmup schedule')
                yield p,c|{'protocol':params},r|dict(warmup=mode,warmup_s=params['warmup_s']),tag,m


def verify(plan,key,model,records,profile):
    sha=digest(model)
    sample=[x for x in records if x['sha']==sha and x.get('warmup','standard')==profile]
    test=list(generate(plan,key,[model],[profile]))
    if len(sample)!=len(test):
        raise ValueError(f'Incomplete series for {model} ({profile})')
    lim=read(Path(plan['limits']))['verification']
    lo,hi=lim['ratio']
    for x,(_,c,case,label,_) in zip(sample,test,strict=True):
        expected=case.copy()
        if 'warmup' not in x and profile=='standard':
            del expected['warmup'],expected['warmup_s']
        if x['policy']!=label or any(x[k]!=str(v) for k,v in expected.items()):
            raise ValueError('Mismatched model environment')
        target=c['protocol']['target']
        actual=float(x['actual'])
        if float(x['cmd'])!=target or not np.isclose(actual-target,float(x['err'])):
            raise ValueError('Invalid error field')
        ok=lo<=actual/target<=hi and not int(x['failed']) and float(x['signed_progress'])>0
        if ok!=bool(int(x['passed'])) or not np.isfinite(actual):
            raise ValueError('Inconsistent result')
    return sample


def describe(data):
    err=np.array([float(x['err']) for x in data])
    return dict(n=len(err),passed=sum(int(x['passed']) for x in data),
                direction=sum(int(x['direction_ok']) for x in data),
                mae=np.abs(err).mean(),mean_error=err.mean(),worst=np.abs(err).max(),
                failed=sum(int(x['failed']) for x in data),
                missed=[(int(x['id']),int(x['delay'])) for x in data if not int(x['passed'])])


def summarize(plan,study):
    for series in study['batches']:
        seed=digest(Path(series['seed']))
        for mode in series['profiles']:
            for key,model in series['models'].items():
                path=Path(model)
                raw=load(Path(series['records'][key]))
                data=verify(plan,seed,path,raw,mode)
                yield dict(group=series['name'],key=seed,profile=mode,policy=key,
                           sha=digest(path),**describe(data))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--plan',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--study',type=Path)
    cli.add_argument('--seed',type=Path)
    cli.add_argument('--profiles',nargs='+',default=['standard'])
    cli.add_argument('--models',nargs='+',type=Path)
    cli.add_argument('--workers',type=int)
    a=cli.parse_args()
    plan=read(a.plan)
    if a.study:
        save(a.out,summarize(plan,read(a.study)))
    else:
        if not (a.models and a.seed and a.workers):
            cli.error('Expected seed, models and worker count')
        key=digest(a.seed)
        with ProcessPoolExecutor(a.workers) as pool:
            save(a.out,pool.map(run,generate(plan,key,a.models,a.profiles)))
        for path in a.models:
            for mode in a.profiles:
                print(path,mode,describe(verify(plan,key,path,load(a.out),mode)))
