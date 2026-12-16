"""Re-evaluate controls using identical seed / delay / command lists."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from gait import read
from v9.probe import jobs
from v6.bench import run
from v7.match import save
from v7.scenario import measure

def commands(a):
    study=read(a.speed)
    cfg=read(a.config)
    spec=read(a.spec)
    for axis,values in study['commands'].items():
        if values!=sorted(set(values)) or min(values)<=0:
            raise ValueError('Expected increasing distinct positive speeds')
        i=cfg['protocol']['axes'].index(axis)
        for speed in sorted(values+[-x for x in values]):
            setup=cfg|{'protocol':cfg['protocol']|{'target':speed}}
            yield setup,spec,a.root,study['mode'],str(a.model),a.model,i

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('config','spec','model','root','lib','study','speed','source','reference','design','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--workers',type=int,required=True)
    a=cli.parse_args()
    a.out.mkdir(parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        save(a.out/'payload.csv',pool.map(run,jobs(a)))
        save(a.out/'speeds.csv',pool.map(measure,commands(a)))
