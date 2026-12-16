"""Summarize matched load, grip, speed, and braking trials without pooling different tests."""
from pathlib import Path
import argparse
import json
import numpy as np
from gait import read
from sim import digest
from v7.match import save,load
from accept.audit import paired,impact
from v91.review import assess,fields
from v91.brake.review import measure


def subset(file,sha):
    rows=load(file)
    if not rows or {r['sha'] for r in rows}!={sha}:
        raise ValueError(f'Unrelated data {file}')
    return rows


def compare(folder,base,plan,out):
    sha=digest(folder/'policy.onnx')
    prior=digest(base)
    cfg=read(Path(plan['config']))['protocol']
    lim=read(Path(plan['study']))['verification']
    root=folder/'results'
    original=base.parent/'results'
    joint=load(root/'joint-detail.csv')
    names=list(dict.fromkeys(x['joint'] for x in joint))
    chosen=load(root/'robust'/'rows.csv')
    most=[]
    for axis in cfg['axes']:
        rows=[r for r in chosen if r['axis']==axis]
        for name in names:
            key='rms_'+name
            diff=fields(rows[::2],key)-fields(rows[1::2],key)
            worst=rows[2*int(np.argmax(diff))]
            most.append(dict(axis=axis,joint=name,over=int((diff>0).sum()),n=len(diff),
                       mean_delta=diff.mean(),max_delta=diff.max(),
                       worst_id=worst['id'],worst_profile=worst['profile']))
    save(out/'risk.csv',most)
    summary={}
    keys=plan['bench']['keys']
    tests=['challenge','fresh-load','probes/payload']
    for test in tests:
        pair=load(root/(test+'.csv'))
        if test=='fresh-load':
            if {r['sha'] for r in pair}!={sha,prior}:
                raise ValueError('Missing counterpart in load replay')
            data=[x for x in pair if x['sha']==sha]
            ref=[x for x in pair if x['sha']==prior]
        else:
            data=subset(root/(test+'.csv'),sha)
            ref=subset(original/(test+'.csv'),prior)
        paired(data,ref,keys)
        for group in sorted({r['kind'] for r in data}):
            result={}
            for label,records in [('prior',ref),('candidate',data)]:
                cases=[r for r in records if r['kind']==group]
                stats=assess(cases,lim)
                stats['correct']=int((fields(cases,'vy')*fields(cases,'cy')>0).sum())
                stats['minimum_ratio']=float((fields(cases,'vy')/fields(cases,'cy')).min())
                result[label]=stats
            summary[test+'-'+group]=result
    series=subset(root/'bench.csv',sha)
    data=impact(series,subset(original/'bench.csv',prior),keys)
    save(out/'contact-change.csv',data)
    for group in ['transfer','probes/speeds','repeat']:
        rows=subset(root/(group+'.csv'),sha)
        old=subset(original/(group+'.csv'),prior)
        if group=='transfer':
            paired(rows,old,['axis','profile','mu','cmd','duration','skip'])
            summary[group]=dict(n=len(rows),passed=sum(int(x['passed']) for x in rows),
               misses=[(x['axis'],x['mu'],x['profile']) for x in rows if not int(x['passed'])])
        if group=='probes/speeds':
            paired(rows,old,['mode','seed','axis','target'])
            ratio=fields(rows,'mean')/fields(rows,'target')
            lo,hi=lim['ratio']
            ok=(ratio>=lo)&(ratio<=hi)&(fields(rows,'min_height')>=cfg['min_height_m'])
            summary[group]=dict(n=len(rows),passed=int(ok.sum()),misses=np.where(~ok)[0].tolist())
        if group=='repeat':
            paired(rows,old,['cy','seed','kind','id',*read(Path(plan['study']))['nominal']])
            for k,t in [('all',rows),('target',[r for r in rows if float(r['cy'])==cfg['target']])]:
                result=measure(t,lim)
                result['stop_misses']=[int(x['id']) for x in t if float(x['full_yaw_deg'])>lim['max_yaw_deg']]
                summary[group+'-'+k]=result
    with (out/'extended.json').open('x') as f:
        json.dump(dict(sha=sha,prior=prior,tests=summary),f,indent=2,allow_nan=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for arg in ('folder','base','plan','out'):
        cli.add_argument('--'+arg,type=Path,required=True)
    args=cli.parse_args()
    compare(args.folder,args.base,read(args.plan),args.out)
