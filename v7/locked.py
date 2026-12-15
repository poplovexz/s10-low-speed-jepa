"""Post-build check. Derive a new random stream directly from the policy bytes."""
import argparse
import re
from pathlib import Path
from sim import digest
from gait import read
from v7.match import align,metrics,save


def select(a):
    seed=int(digest(a.model),16)
    study=a.study.read_text()
    part='[holdout]'
    before,after=study.split(part)
    modified,n=re.subn(r'(?m)^seed\s*=\s*\d+$',f'seed={seed}',after)
    if n!=1:
        raise ValueError('Missing seed')
    with a.output.open('x') as f:
        f.write(before+part+modified)


def measure(a):
    spec=read(a.spec)
    rules=read(a.rules)
    roles=rules['files']
    labels={digest(a.model):roles['candidate']}
    labels.update({spec[k]['sha']:roles[k] for k in ('peer','history')})
    paired=align([a.raw],rules['groups']['bench'],labels,list(labels.values()))
    seeds={int(r['seed']) for r in paired}
    first=int(digest(a.model),16)
    length=read(a.study)['holdout']['trials']
    if seeds!=set(range(first,first+length)) or len(paired)!=length*len(labels):
        raise ValueError('Seed or count mismatch')
    save(a.dest/'locked.csv',paired)
    result=list(metrics(paired))
    save(a.dest/'locked-summary.csv',result)
    candidate=next(r for r in result if r['policy']==roles['candidate'])
    for row in result:
        if row!=candidate and any(row[key]<=candidate[key] for key in rules['review']['primary']):
            raise ValueError('Post-build comparison needs review')
    if candidate['failed'] or candidate['nonpositive']:
        raise ValueError('Post-build simulation failed')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for label in ('model','study'):
        p.add_argument('--'+label,type=Path,required=True)
    sub=p.add_subparsers(dest='mode',required=True)
    sub.add_parser('init').add_argument('--output',type=Path,required=True)
    collect=sub.add_parser('review')
    for label in ('spec','rules','raw','dest'):
        collect.add_argument('--'+label,type=Path,required=True)
    opts=p.parse_args()
    (select if opts.mode=='init' else measure)(opts)
