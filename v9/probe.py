"""Re-evaluate a recorded payload case and one-factor controls with matched noise."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from gait import read
from sim import digest
from v6.bench import run
from v7.match import load, save

def jobs(a):
    cfg = read(a.config)
    design = read(a.design)['diagnostic']
    bench = read(a.study)
    records = [row for row in load(a.source) if row['kind'] == design['section']]
    base, = [row for row in records if int(row['id']) == design['anchor']]
    if digest(a.reference) != base['sha']:
        raise ValueError('Reference model mismatch')
    default = dict(mass=0., offset=0., mu=cfg['protocol']['nominal_mu'])
    controls = {key:float(base[key]) for key in design['controls']}
    variants = [controls] + [controls | {key:default[key]} for key in controls]
    if any(v == controls for v in variants[1:]):
        raise ValueError('The anchor needs non-nominal values for each factor')
    for factors in variants:
        for delay in bench[design['section']]['delays']:
            linked, = [r for r in records if int(r['delay']) == delay and
                       all(float(r[k]) == v for k,v in factors.items())]
            for i in range(design['seed_count']):
                seed = int(base['seed']) + i * design['seed_step']
                case = dict(kind=design['section'], **factors, delay=delay,
                            noise=float(base['noise']), seed=seed,
                            cmd=[float(base[k]) for k in ('cx','cy','cw')])
                yield cfg,a,bench,int(linked['id']),case,a.model

if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for name in ('config','study','root','lib','design','model','source','reference','out'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--workers',type=int,required=True)
    args=cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        save(args.out,pool.map(run,jobs(args)))
