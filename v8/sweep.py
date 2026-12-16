"""Probe transition speeds with entirely separate, repeatably initialized runs."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from gait import read
from v7.match import save
from v7.scenario import measure


def jobs(a):
    cfg=read(a.config)
    spec=read(a.spec)
    study=read(a.study)
    for axis,speeds in study['commands'].items():
        if speeds!=sorted(set(speeds)):
            raise ValueError('Expected increasing, distinct speeds')
        idx=cfg['protocol']['axes'].index(axis)
        for speed in speeds:
            setup=cfg|{'protocol':cfg['protocol']|{'target':speed}}
            yield setup,spec,a.root,study['mode'],str(a.model),a.model,idx


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('root','model','out','config','spec','study'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    options=cli.parse_args()
    with ProcessPoolExecutor(options.workers) as pool:
        save(options.out,pool.map(measure,jobs(options)))
