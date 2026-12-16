"""Checkpoint complete rows from the standard runners. Never drop a failed scenario."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import csv
import argparse
from gait import read
from sim import digest
from v6 import bench,terrain
from v7 import atlas
from v7.match import load
from v9 import challenge,pair,probe
from v91.brake import test as brake


def tasks(args):
    plan=read(args.plan)
    stage=args.stage
    opt=plan['shared']|plan['blind' if stage=='challenge' else stage]
    a=SimpleNamespace(**{k:Path(v) if isinstance(v,str) else v for k,v in opt.items()})
    a.model=args.model
    if stage=='yaw':
        from calibrate.delay import generate,run
        return run,list(generate(read(a.risk),digest(a.frozen),[a.model,args.base],a.profiles)),{}
    if stage=='terrain':
        cfg,study=read(a.config),read(a.study)
        study['contact']=read(a.audit)['contact']
        return terrain.run,[(a,cfg,study,item,a.model) for item in terrain.courses(cfg,study)],{}
    if stage in ['blind','challenge']:
        a.policies=[args.model,args.base] if stage=='blind' else [args.model]
        a.frozen=args.model if stage=='blind' else args.base
        n=len(a.policies)
        work=[(c,a,s,i//n,item,m) for i,(c,_,s,_,item,m) in enumerate(challenge.jobs(a))]
        return bench.run,work,{}
    if stage=='bench':
        c,s=read(a.config),read(a.study)
        work=[(c,a,s,j,r,a.model) for j,r in enumerate(bench.jobs(c,s,a.sections))]
        return bench.run,work,{}
    if stage=='payload':
        return bench.run,list(probe.jobs(a)),{}
    if stage=='speeds':
        return pair.measure,list(pair.commands(a)),{}
    if stage=='repeat':
        a.mode=stage
        return brake.run,list(brake.jobs(a)),{}
    if stage=='atlas':
        a.data=args.maps
        a.load=read(a.audit)['contact']['load_n']
        _,cases=atlas.inputs(a)
        return atlas.run,[(i,a.model) for i in range(len(cases))],dict(initializer=atlas.init,initargs=(a,))
    raise ValueError(stage)


def stream(args):
    function,items,init=tasks(args)
    prior=load(args.out) if args.out.exists() else []
    n=len(prior)
    if n and not args.resume:
        raise FileExistsError(args.out)
    if n>len(items):
        raise ValueError('Unrecognized checkpoint size')
    fingerprint=digest(args.model)
    for i,r in enumerate(prior):
        expected=digest(items[i][-1]) if args.stage in ['blind','yaw'] else fingerprint
        if None in r or None in r.values() or r['sha']!=expected:
            raise ValueError('Mismatched checkpoint')
    if n==len(items):
        return
    args.out.parent.mkdir(exist_ok=True,parents=True)
    first=max(0,n-1)
    with ProcessPoolExecutor(args.workers,**init) as pool,args.out.open('a',newline='') as f:
        for j,row in enumerate(pool.map(function,items[first:]),first):
            if j==first:
                writer=csv.DictWriter(f,fieldnames=row.keys())
                if n:
                    if {k:str(v) for k,v in row.items()}!=prior[-1]:
                        raise ValueError('Boundary record did not reproduce')
                    continue
                writer.writeheader()
            writer.writerow(row)
            f.flush()
    print(args.stage,'complete',len(items),'starting from',n,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('model','plan','out','base','maps'):
        cli.add_argument('--'+k,type=Path,required=k not in ['maps','base'])
    cli.add_argument('--stage',required=True)
    cli.add_argument('--workers',type=int,required=True)
    cli.add_argument('--resume',action='store_true')
    stream(cli.parse_args())
