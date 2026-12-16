"""Inspect each test family separately. No cross-suite averages or award predictions."""
import argparse
from pathlib import Path
import json
import numpy as np
from gait import read
from sim import digest
from v7.match import load,save
from v91.review import fields,assess
from accept.audit import paired,parse


def evidence(root,sha,plan):
    out={}
    lim=read(Path(plan['study']))['verification']
    cfg=read(Path(plan['config']))
    p=cfg['protocol']
    def records(name):
        rows=load(root/(name+'.csv'))
        if not rows or any(r['sha']!=sha for r in rows):
            raise ValueError('Unexpected model in '+name)
        return rows
    paired_results=parse(root/'robust'/'summary.json')
    if paired_results['sha']!=sha:
        raise ValueError('Unrelated paired study')
    out['core']=paired_results['checks']
    for key in ['probes/payload','challenge','bench','repeat']:
        rows=records(key)
        groups={}
        for name in sorted({r['kind'] for r in rows}):
            subset=[r for r in rows if r['kind']==name and not float(r.get('cw',0))]
            if not subset:
                continue
            groups[name]=assess(subset,lim)
        out[key]=groups
    for key in ['probes/speeds','load-check','load-fresh','axes']:
        rows=records(key)
        ratio=fields(rows,'mean')/fields(rows,'target')
        lo,hi=lim['ratio']
        height=fields(rows,'min_height')
        ok=(ratio>=lo)&(ratio<=hi)&(height>=p['min_height_m'])
        out[key]=dict(n=len(rows),within=int(ok.sum()),direction=int((ratio>0).sum()),
                      min_ratio=float(ratio.min()),max_ratio=float(ratio.max()),
                      missed=np.where(~ok)[0].tolist())
    logs={}
    for path in sorted((root/'traces').glob('*.csv')):
        rows=load(path)
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as poses:
            if str(poses['sha'])!=sha or len(poses['qpos'])!=len(rows):
                raise ValueError('Inconsistent trace '+path.name)
            duration=len(rows)*float(poses['dt'])
        peak=max(fields(rows,k).max() for k in rows[0] if k.startswith('normal_'))
        yaw=np.degrees(np.unwrap(fields(rows,'yaw')))
        logs[path.stem]=dict(s=duration,peak_N=float(peak),
            heading_deg=float(abs(yaw-yaw[0]).max()),height=float(fields(rows,'z').min()),
            tilt_deg=float(np.degrees(fields(rows,'tilt').max())))
    if not logs:
        raise ValueError('Missing continuous traces')
    out['traces']=logs
    return out


def gait(root,sha,plan,output):
    data=parse(root/'scenarios.json')
    names=parse(root/'groups.json')
    if data['sha']!=sha or names['sha']!=sha:
        raise ValueError('Gait table hash mismatch')
    source=parse(Path(plan['groups_reference']))
    matched=paired(data['records'],source['scenarios'],['name','duration_s'])
    table=[]
    for group,cases in names['records'].items():
        pairs=[(a,b) for a,b in matched if a['name'] in cases]
        if len(pairs)!=len(cases) or any(a[k]!=b[k] for a,b in pairs for k in ['cmd','ss_window_s','terrain','stress_tag']):
            raise ValueError('Unmatched gait records')
        for k in plan['gait']['keys']:
            scores,base=np.array([(a[k],b[k]) for a,b in pairs]).T
            table.append(dict(group=group,key=k,n=len(scores),candidate=scores.mean(),
                         factory=base.mean(),difference=scores.mean()-base.mean(),
                         higher=int((scores>base).sum())))
    save(output/'gait.csv',table)


def report(folder,plan,out):
    root=folder/'results'
    tag=digest(folder/'policy.onnx')
    data=evidence(root,tag,plan)
    gait(root,tag,plan,out)
    with (out/'matrix.json').open('x') as file:
        json.dump(dict(sha=tag,**data),file,indent=2,allow_nan=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ['folder','out','plan']:
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    report(args.folder,read(args.plan),args.out)
