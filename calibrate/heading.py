"""Recheck actual heading for previous misses and for the largest absolute errors."""
import argparse
from pathlib import Path
from v7.match import load,save
from sim import digest
from gait import read
from accept.robust import jobs
from accept.heading import trace


def analyze(a):
    plan=read(a.plan)
    policy=a.folder/'policy.onnx'
    label=plan['paired']['yaw_axis']
    def turns(path,model):
        key=digest(model)
        return {int(r['id']):r for r in load(path/'rows.csv') if r['axis']==label and r['sha']==key}
    original=turns(a.base.parent/'results'/'robust',a.base)
    old={k for k,r in original.items() if not int(r['passed'])}
    a.out.mkdir()
    changes=[]
    for name,reference in [('paired',a.base),('robust',policy)]:
        current=turns(a.folder/'results'/name,policy)
        ids={k for k,r in current.items() if not int(r['passed'])}
        ids.add(max(current,key=lambda k:abs(float(current[k]['err']))))
        if name=='paired':
            ids.update(old)
        for task in jobs(plan,policy,digest(reference)):
            _,cfg,scenario,tag,_=task
            i=scenario['id']
            if i not in ids or scenario['axis']!=label or tag!='candidate':
                continue
            r=current[i]
            if any(str(v)!=r[k] for k,v in scenario.items()):
                raise ValueError('Wrong conditions')
            note,points=trace(task)
            if note['sampled']!=float(r['actual']):
                raise ValueError('Not reproducible')
            save(a.out/f'{name}-{i}.csv',points)
            changes.append(dict(series=name,prior_miss=int(name=='paired' and i in old),
                prior_speed=original[i]['actual'] if name=='paired' else '',**note))
    save(a.out/'summary.csv',changes)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('folder','base','plan','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    analyze(cli.parse_args())
