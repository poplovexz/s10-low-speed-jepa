"""Replay the parent's entire locked matrix and vary stop phase on fresh conditions."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from v91.stress import conditions,run
from gait import read
from sim import digest
from v7.match import save


def phase_tests(a,study):
    plan=read(a.phase)['phase']
    tests=study['verification']
    rng=np.random.default_rng(int(digest(a.seed_model or a.model),16))
    delays=plan['delays']
    for y in plan['speeds']:
        for i in range(plan['samples']):
            env=study['nominal']|dict(mu=rng.uniform(*plan['surface']),mass=rng.uniform(*plan['extra_mass']),
                offset=rng.uniform(*plan['offset']),delay=delays[i%len(delays)],noise=rng.uniform(*plan['noise']))
            yield y,'phase',env,int(rng.integers(tests['noise_limit']))


def jobs(a):
    study=read(a.study)
    if a.mode=='repeat':
        for i,case in enumerate(conditions(study,a.parent)):
            yield a,i,a.model,case
    else:
        for i,case in enumerate(phase_tests(a,study)):
            for model in [a.reference,a.parent,a.model]:
                yield a,i,model,case


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('config','study','root','lib','bench','reference','parent','model','out','phase','params'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--seed-model',type=Path)
    cli.add_argument('--workers',required=True,type=int)
    cli.add_argument('--mode',choices=['repeat','phase'],required=True)
    opts=cli.parse_args()
    with ProcessPoolExecutor(opts.workers) as pool:
        save(opts.out,pool.map(run,jobs(opts)))
