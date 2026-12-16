"""Stratified extrapolation under signed offsets. Cases are shared across models."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import itertools
import numpy as np
from sim import digest
from gait import read
from v6.bench import run
from v7.match import save

def jobs(a):
    cfg=read(a.config)
    ref=read(a.bench)
    tests=read(a.study)
    seed=int(digest(a.frozen),16) if a.frozen else tests['development']['seed']
    generator=np.random.default_rng(seed)
    for group,s in tests['suite'].items():
        for sign,delay,j in itertools.product(s['direction'],s['delay'],range(s['reps'])):
            y=generator.uniform(*s['speed'])
            if 'target' in s:
                y=s['target']
            factors={k:generator.uniform(*s[k]) for k in ('mu','mass','offset','noise')}
            factors['offset']*=sign
            scenario=dict(kind=group,delay=delay,cmd=[0.,y,0.],
                          seed=int(generator.integers(tests['noise_limit'])),**factors)
            for policy in a.policies:
                yield cfg,a,ref,j,scenario,policy

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('config','root','lib','bench','study','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--frozen',type=Path)
    cli.add_argument('--workers',required=True,type=int)
    cli.add_argument('--policies',type=Path,nargs='+',required=True)
    args=cli.parse_args()
    n=len(args.policies)
    todo=[(c,a,s,i//n,scenario,path) for i,(c,a,s,_,scenario,path) in enumerate(jobs(args))]
    with ProcessPoolExecutor(args.workers) as pool:
        save(args.out,pool.map(run,todo))
