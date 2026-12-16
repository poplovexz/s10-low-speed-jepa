"""Check repeat/phase pairing and summarize each trajectory including the stop."""
import argparse
from pathlib import Path
import json
import numpy as np
from sim import digest
from gait import read
from v7.match import load
from v91.review import fields,pair,assess


def measure(rows,lim):
    result=assess(rows,lim)
    for key in ['brake_peak','full_yaw_deg','tilt_deg','stop_dy','stop_max_dy','stop_reverse','stop_end']:
        if key in rows[0]:
            x=np.abs(fields(rows,key))
            result[key]=dict(mean=float(x.mean()),p95=float(np.quantile(x,lim['quantile'])),max=float(x.max()))
    result['whole_pass']=sum(int(r['passed']) and float(r['full_yaw_deg'])<=lim['max_yaw_deg'] for r in rows)
    return result


def check(a):
    d=a.base/'results'
    spec=read(a.study)
    lim=spec['verification']
    models=[a.reference,a.base,a.first,a.second]
    hashes=[digest(f/'policy.onnx') for f in models]
    if len(set(hashes))!=len(models):
        raise ValueError('Distinct models required')
    cond=['cy','seed','kind',*spec['nominal']]
    rows=load(d/'stress.csv')
    for f in (a.first,a.second):
        rows+=load(f/'results'/'repeat.csv')
    source=list(pair(rows,hashes,cond))
    if len(rows)!=len(source)*len(models) or len(source)!=len(load(d/'changes.csv')):
        raise ValueError('Discrepancy in reference cases')
    def combine(groups,ids):
        return {str(models[j]):measure([r[i] for r in groups],lim) for i,j in enumerate(ids)}
    results={'repeat':combine(source,range(len(models)))}
    plan=read(a.first/'phase.toml')['phase']
    for label,inputs,ids in [
        ('shared',[(a.first,'phase'),(a.second,'shared')],[0,1,2,3]),
        ('fresh',[(a.second,'fresh')],[0,1,3])]:
        data=[]
        for k,(folder,tag) in enumerate(inputs):
            block=load(folder/'results'/(tag+'.csv'))
            if k:
                old=[r for r in data if r['sha'] in hashes[:2]]
                if old!=[r for r in block if r['sha'] in hashes[:2]]:
                    raise ValueError('Control trajectories did not reproduce')
                block=[r for r in block if r['sha'] not in hashes[:2]]
            data+=block
        matched=list(pair(data,[hashes[i] for i in ids],cond+['move_s']))
        if len(matched)!=plan['samples']*len(plan['speeds']) or len(data)!=len(matched)*len(ids):
            raise ValueError(f'Incomplete {label} runs')
        results[label]=combine(matched,ids)
    # Verify the moving part of each locked case independently of the stop.
    results['changed_in_motion']={}
    for j in (2,3):
        results['changed_in_motion'][str(models[j])]=sum(any(r[1][k]!=r[j][k] for k in
            ['vy','progress','yaw_deg','impact','slide','tau2']) for r in source)
    dynamics={}
    for i,f in enumerate(models):
        path=f/'results'/'traces'/'continuous.csv'
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as data:
            if str(data['sha'])!=hashes[i]:
                raise ValueError(f'Trace mismatch for {f}')
        g=load(path)
        y=np.unwrap(fields(g,'yaw'))
        dynamics[str(f)]=dict(yaw=float(np.degrees(abs(y-y[0])).max()),
            tilt=float(np.degrees(fields(g,'tilt')).max()),
            impact=max(float(fields(g,k).max()) for k in g[0] if k.startswith('normal_')),
            error=float(np.abs(fields(g,'vy')-fields(g,'cy')).mean()))
    results['continuous']=dynamics
    with a.out.open('x') as stream:
        json.dump(results,stream,indent=2,allow_nan=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('reference','base','first','second','study','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    check(cli.parse_args())
