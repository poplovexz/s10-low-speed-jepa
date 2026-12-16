"""Rerun selected candidates on identical conditions. Cases are never reassigned."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from sim import digest
from gait import read
from v7.match import load,save
from accept.robust import jobs,run
from calibrate.lateral import stats


def validate(args):
    risk=read(args.risk)
    method=read(args.study)
    series=[(i,p,digest(p)) for i,p in enumerate(args.models)]
    originals=load(args.reference) if args.reference else []
    selected=[r for r in originals if r['profile']=='mixed' and r['axis']==args.axis]
    compare=[r for r in selected if r['policy']=='candidate']
    baseline=series[0][-1]
    if compare and {r['sha'] for r in compare}!={baseline}:
        raise ValueError('Baseline mismatch')
    draw=digest(args.seed)
    def inputs():
        for i,path,key in series:
            for spec,cfg,case,label,m in jobs(risk,path,draw):
                if case['axis']!=args.axis or case['profile']!='mixed':
                    continue
                if label=='factory' and (i or selected):
                    continue
                if i==0 and selected:
                    current,=[row for row in compare if int(row['id'])==case['id']]
                    if any(str(v)!=current[k] for k,v in case.items()):
                        raise ValueError('Mismatched reference environments')
                    continue
                yield spec,cfg,case,label,m
    args.out.mkdir()
    with ProcessPoolExecutor(args.workers) as pool:
        save(args.out/'all.csv',selected+list(pool.map(run,inputs())))
    rows=load(args.out/'all.csv')
    method['reference']=str(args.out/'all.csv')
    method['activation']['axis']=args.axis
    headers=[]
    for i,m,h in series:
        records=[r for r in rows if r['sha']==h]
        ids=[r['id'] for r in records]
        if len(ids)!=len(set(ids)) or len(ids)!=len([r for r in rows if r['policy']=='factory']):
            raise ValueError('Non-paired runs')
        summary=stats(method,records)
        misses=[int(r['id']) for r in records if int(r['passed'])!=1]
        headers.append(dict(path=str(m),sha=h,key=draw,misses=misses,**summary))
        print(m,misses,*[round(summary[k],4) for k in ('error','yaw','mean_total','over','excess','force','peak','brake')])
    save(args.out/'summary.csv',headers)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('risk','study','out','seed'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--models',required=True,nargs='+',type=Path)
    cli.add_argument('--reference',type=Path)
    cli.add_argument('--axis',required=True)
    cli.add_argument('--workers',required=True,type=int)
    validate(cli.parse_args())
