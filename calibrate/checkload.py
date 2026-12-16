"""Replay adverse load conditions when deciding if a support change should be retained."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from gait import read
from sim import digest
from v7.match import load,save
from accept.robust import jobs,run


def probes(plan,files):
    risk=read(Path(plan['risk']))
    cfg=read(Path(risk['config']))
    protocol=cfg['protocol']
    study=read(Path(risk['limits']))
    nominal=study['nominal']
    key=digest(Path(plan['source']))
    axis=plan['axis']
    failures=load(Path(plan['adverse']))
    subset=[r for r in failures if r['kind']==plan['group'] and r['sha']==key and
            float(r['vy'])/float(r['cy'])<plan['minimum_ratio']]
    if not subset:
        raise ValueError('No adverse cases')
    for model in files:
        for p,c,r,tag,path in jobs(risk,model,key):
            if tag=='candidate' and r['axis']==axis and r['profile'] in plan['long']:
                yield p,c,r,tag,path
    for row in subset:
        if float(row['cy'])!=protocol['target'] or float(row['pre_s']) or float(row['cw']) or float(row['cx']):
            raise ValueError('Incompatible command')
        env={k:float(row[k]) for k in ('mu','mass','offset','noise','duration','kd')}
        env.update(delay=int(row['delay']),seed=int(row['seed']),inertia_scale=float(row['scale']))
        case=dict(id=int(row['id']),profile=plan['group'],axis=axis,**(nominal|env))
        for model in files:
            yield risk|{'reference':plan['window']},cfg,case,'candidate',model


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--plan',type=Path,required=True)
    cli.add_argument('--models',type=Path,nargs='+',required=True)
    cli.add_argument('--workers',type=int,required=True)
    cli.add_argument('--out',type=Path,required=True)
    a=cli.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        save(a.out,pool.map(run,probes(read(a.plan),a.models)))
    results=load(a.out)
    for path in a.models:
        rows=[r for r in results if r['sha']==digest(path)]
        print(path,round(max(float(r['yaw_peak_deg']) for r in rows),2),
              round(min(float(r['actual']) for r in rows),5),[r['id'] for r in rows if not int(r['passed'])])
