"""Paired audit of controller performance. Never converts a proxy to temperature."""
import argparse
from pathlib import Path
import json
import numpy as np
from gait import read
from sim import digest
from v7.match import load, save
from v91.brake.review import measure


def parse(file):
    return json.loads(file.read_text())


def align(rows,keys):
    by_key={tuple(r[k] for k in keys):r for r in rows}
    if len(by_key)!=len(rows) or not rows:
        raise ValueError('Duplicate or missing cases')
    return by_key


def paired(policy,prior,keys):
    x,y=(align(rows,keys) for rows in (policy,prior))
    if x.keys()!=y.keys():
        raise ValueError('Unpaired environments')
    return [(x[k],y[k]) for k in x]


def impact(rows,ref,keys):
    joined=paired(rows,ref,keys)
    result=[]
    for group in [*dict.fromkeys(r['kind'] for r in rows),None]:
        subset=[pair for pair in joined if group is None or pair[0]['kind']==group]
        def values(i,key):
            return np.array([float(x[i][key]) for x in subset])
        y=values(0,'vy')
        cmd=values(0,'cy')
        u,v=values(0,'impact'),values(1,'impact')
        result.append(dict(section=group or 'all',n=len(subset),force=float(u.mean()),maximum=float(u.max()),
                    before=float(v.mean()),before_max=float(v.max()),higher=int((u>v).sum()),
                    failed=int(values(0,'failed').sum()),wrong_way=int((y*cmd<=0).sum()),
                    lateral_mae=float(np.abs(y-cmd).mean()),yaw_deg=float(np.degrees(values(0,'peak').max())),
                    shake=float(values(0,'shake').mean()),slide=float(values(0,'slide').mean())))
    return result


def courses(rows,ref,section):
    rows=paired(rows,ref,section['keys'])
    def data(i,key):
        return np.array([int(x[i][key]) for x in rows],bool)
    good,base=[data(i,section['success']) for i in range(2)]
    return dict(n=len(rows),complete=int(good.sum()),stock=int(base.sum()),
                lost=np.where(base&~good)[0].tolist(),failures=np.where(data(0,'failed'))[0].tolist(),
                incomplete=np.where(~good)[0].tolist())


def thermal(folder,source):
    cases=parse(folder/'groups.json')['records']
    stock={r['name']:r for r in parse(source)['scenarios']}
    table=[]
    for row in load(folder/'joint-load.csv'):
        group,j=row['group'],row['joint']
        base=[stock[name] for name in cases[group]]
        rms=np.sqrt(np.mean([r['per_joint_rms_nm'][j]**2 for r in base]))
        energy=np.mean([r['per_joint_sum_tau2'][j] for r in base])
        table.append(dict(group=group,joint=j,rms=float(row['rms_nm']),base_rms=rms,
                          integral=float(row['mean_sum_tau2']),base_integral=energy,
                          ratio=max(float(row['rms_nm'])/rms,float(row['mean_sum_tau2'])/energy)))
    return table


def evaluate(folder,plan,out):
    tag=digest(folder/'policy.onnx')
    root=folder/'results'
    study=read(Path(plan['study']))
    source=read(Path(plan['config']))['source']
    out.mkdir(parents=True)
    results=dict(sha=tag)
    def data(key):
        rows=load(root/(key+'.csv'))
        if not rows or any(r['sha']!=tag for r in rows):
            raise ValueError(key+' results differ from export')
        return rows
    if (root/'screen.json').exists():
        screen=parse(root/'screen.json')
        if screen['sha']!=tag:
            raise ValueError('Wrong model in screening report')
        table=thermal(root,Path(plan['groups_reference']))
        results.update(screen,comparisons_group=len(table),worst_group_ratio=max(x['ratio'] for x in table),
                       groups_over=sum(int(x['ratio']>1) for x in table))
        save(out/'group-comparison.csv',table)
    if (root/'bench.csv').exists():
        report=impact(data('bench'),load(Path(plan['bench_reference'])),plan['bench']['keys'])
        save(out/'contact.csv',report)
        results['bench']=report[-1]
    for name in ('terrain','atlas'):
        if (root/(name+'.csv')).exists():
            stock=load(Path(plan['reference'])/(name+'.csv'))
            baseline=[row for row in stock if row['sha']==source['sha256']]
            results[name]=courses(data(name),baseline,plan[name])
    for name in ('repeat','shared','fresh'):
        f=root/(name+'.csv')
        if f.exists():
            rows=[r for r in load(f) if r['sha']==tag]
            results[name]=measure(rows,study['verification'])
    for name in ('sdk-nominal','sdk-precision'):
        if (root/(name+'.csv')).exists():
            rows=data(name)
            results[name]=dict(n=len(rows),max_delta=max(float(x['max_speed_delta']) for x in rows),
                               failures=sum(int(x['failed']) for x in rows))
    with (out/'metrics.json').open('x') as f:
        json.dump(results,f,indent=2,allow_nan=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('folder','plan','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    a=cli.parse_args()
    evaluate(a.folder,read(a.plan),a.out)
