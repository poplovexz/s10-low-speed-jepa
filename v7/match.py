"""Align local simulator records by scene, retaining provenance and adverse results."""
import argparse
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from sim import digest
from gait import read


def load(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def save(path,rows):
    rows=list(rows)
    if not rows:
        raise ValueError(f'No data for {path}')
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def align(paths,fields,labels,expected):
    out=defaultdict(dict)
    for path in paths:
        for row in load(path):
            name=labels.get(row['sha'])
            if name not in expected:
                continue
            key=tuple(row[k] for k in fields)
            if key in out[name]:
                raise ValueError(f'Duplicate scene for {name}: {key}')
            row['policy']=name
            out[name][key]=row
    if set(out)!=set(expected):
        raise ValueError(f'Missing model in {paths}: {set(expected)-set(out)}')
    keys=list(out[expected[0]])
    for name in expected:
        if out[name].keys()!=out[expected[0]].keys():
            raise ValueError(f'Unpaired conditions for {name} in {paths}')
    return [out[n][k] for k in keys for n in expected]


def group(rows,*fields):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return groups


def metrics(rows):
    for (name,section),items in group(rows,'policy','kind').items():
        def a(key):
            return np.array([float(r[key]) for r in items])
        e=np.abs(a('vy')-a('cy'))
        y=np.degrees(a('peak'))
        yield dict(policy=name,section=section,n=len(items),failed=int(a('failed').sum()),
                   nonpositive=int((a('vy')<=0).sum()),mae=e.mean(),max_error=e.max(),
                   sd=a('sd').mean(),slide_mm=a('slide').mean()*1000,
                   peak_deg=y.mean(),worst_deg=y.max(),force_n=a('impact').mean(),
                   worst_n=a('impact').max(),rms_nm=a('rms').mean(),roll_sd=np.degrees(a('roll_angle')).mean(),
                   yaw_speed_sd=a('shake').mean(),stop_mm=np.abs(a('stop_y')).mean()*1000)


def three(rows,cfg,source):
    target=cfg['protocol']['target']
    for (name,mode),items in group(rows,'policy','mode').items():
        values={r['axis']:float(r['mean']) for r in items}
        if set(values)!=set(cfg['protocol']['axes']) or len(items)!=len(values):
            raise ValueError('Incomplete or repeated axes')
        err=[abs(v-target)/target for v in values.values()]
        y=next(r for r in items if r['axis']=='Y')
        yield dict(policy=name,mode=mode,source=source,**values,
                   mean_error_pct=np.mean(err)*100,lateral_sd=float(y['sd']),
                   lateral_yaw_sd=float(y['wz_sd']))


def noise(rows):
    for (name,mode),items in group(rows,'policy','mode').items():
        err=np.array([float(r['mean'])-float(r['target']) for r in items])
        speed=np.array([float(r['mean']) for r in items])
        yield dict(policy=name,mode=mode,n=len(items),positive=int((speed>0).sum()),
                   mae=np.abs(err).mean(),worst=np.abs(err).max(),
                   minimum=speed.min(),maximum=speed.max())


def courses(rows,reference,keys):
    field='finished' if 'finished' in rows[0] else 'passed'
    def index(items,column):
        return {tuple(row[k] for k in keys) for row in items if int(row[column])}
    base=[r for r in rows if r['policy']==reference]
    factory=index(base,field)
    for (name,),items in group(rows,'policy').items():
        done=index(items,field)
        crossed=index(items,'crossed') if field=='finished' else done
        failures=index(items,'failed')
        yield dict(policy=name,n=len(items),crossed=len(crossed),finished=len(done),
                   failed=len(failures),lost=len(factory-done),added=len(done-factory),
                   new_failures=len(failures-index(base,'failed')))


def main(a):
    cfg=read(a.config)
    rules=read(a.rules)
    spec=read(a.spec)
    names=rules['files']
    base=names['baseline']
    labels={cfg['source']['sha256']:base,digest(a.model):names['candidate'],digest(a.prior):names['prior']}
    for role in ('peer','history'):
        labels[spec[role]['sha']]=names[role]
    if len(labels)!=len(names)-1:
        raise ValueError('Comparison model hashes overlap')
    a.out.mkdir(exist_ok=False,parents=True)
    for kind in ('bench','fresh','terrain','atlas','axes','noise','blind'):
        paths=getattr(a,kind)
        if not paths:
            continue
        expected=[names[k] for k in ('candidate','peer','history')]
        fieldset={'fresh':'bench','noise':'axes','blind':'axes'}.get(kind,kind)
        if kind in ('bench','axes','terrain','noise'):
            expected.append(names['prior'])
        if kind in ('terrain','atlas'):
            expected.append(base)
        keys=rules['groups'][fieldset]
        rows=align(paths,keys,labels,expected)
        save(a.out/(kind+'.csv'),rows)
        if fieldset=='bench':
            merged=(dict(r,kind=rules['review']['aggregate']) for r in rows)
            summary=[*metrics(rows),*metrics(merged)] if kind=='bench' else metrics(rows)
        elif fieldset in ('terrain','atlas'):
            summary=courses(rows,base,keys)
        elif kind=='axes':
            public=[dict(r,policy=r['version']) for r in load(a.public)]
            summary=[*three(rows,cfg,'local'),*three(public,cfg,'published')]
        else:
            summary=noise(rows)
        save(a.out/(kind+'-summary.csv'),summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('config','model','prior','public','rules','spec','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('bench','fresh','terrain','atlas','axes','noise','blind'):
        parser.add_argument('--'+name,type=Path,nargs='+')
    main(parser.parse_args())
