"""Descriptive paired differences. Fixed-benchmark rows are not physical IID samples."""
from pathlib import Path
import argparse
import numpy as np
from gait import read
from v7.match import group,load,save


def sample(values,spec,rng):
    n=len(values)
    count=spec['repeats']
    sections=[]
    for start in range(0,count,spec['chunk']):
        idx=rng.integers(n,size=(min(spec['chunk'],count-start),n))
        sections.append(values[idx].mean(1))
    return np.quantile(np.concatenate(sections),spec['quantiles'],axis=0)


def compute(a):
    cfg=read(a.rules)
    names=cfg['files']
    review=cfg['review']
    spec=cfg['uncertainty']
    rng=np.random.default_rng(spec['seed'])
    measures={'mae':lambda r:abs(float(r['vy'])-float(r['cy'])),
              'sd':lambda r:float(r['sd']),
              'slide_mm':lambda r:float(r['slide'])*1000,
              'peak_deg':lambda r:np.degrees(float(r['peak'])),
              'force_n':lambda r:float(r['impact'])}
    def row(item):
        return np.array([measures[k](item) for k in review['primary']])
    for file in ('bench','fresh','locked'):
        folder=a.folder if file=='locked' else a.folder/'comparison'
        rows=load(folder/(file+'.csv'))
        groups=[(file,rows)]
        if file=='bench':
            key=review['section']
            groups.append((key,[r for r in rows if r['kind']==key]))
        for label,values in groups:
            scenes=group(values,*cfg['groups']['bench'])
            for tag in ('peer','history'):
                other=names[tag]
                diff=[]
                for records in scenes.values():
                    indexed={r['policy']:row(r) for r in records}
                    if len(indexed)!=len(records):
                        raise ValueError('Duplicate model')
                    diff.append(indexed[names['candidate']]-indexed[other])
                delta=np.asarray(diff)
                lo,hi=sample(delta,spec,rng)
                for i,key in enumerate(review['primary']):
                    x=delta[:,i]
                    yield dict(sample=label,reference=other,metric=key,n=len(x),
                               lower=int((x<0).sum()),equal=int((x==0).sum()),higher=int((x>0).sum()),
                               mean_delta=x.mean(),low=lo[i],high=hi[i])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('rules','folder','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    args=p.parse_args()
    save(args.out,compute(args))
