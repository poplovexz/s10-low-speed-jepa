"""Replay an exceptional heightmap trace and report which stop condition fired."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from gait import read
from v7.match import load,save
from sim import digest
from v7 import atlas


def inspect(a):
    spec=read(a.plan)
    opts=SimpleNamespace(**{k:Path(v) for k,v in (spec['shared']|spec['atlas']).items()})
    opts.data=a.maps
    opts.load=read(opts.audit)['contact']['load_n']
    atlas.init(opts)
    model=atlas.model
    policy=a.folder/'policy.onnx'
    source=load(a.folder/'results'/'atlas.csv')
    records=[]
    def traced(case,path):
        sim,ground=model(case,path)
        coord=atlas.bank['coordinate']
        step=sim.step
        def wrapper(cmd):
            step(cmd)
            pos=sim.d.qpos[:3]
            i,j=((pos[:2]-coord[0])/(coord[1]-coord[0])).round().astype(int)
            inside=0<=i<len(coord) and 0<=j<len(coord)
            height=pos[2]-ground[j,i] if inside else None
            c=sim.d.xmat[sim.base,-1]
            tilt=float(np.degrees(np.arccos(np.clip(c,-1.,1.))))
            frame=dict(frame=len(records),x=pos[0],y=pos[1],z=pos[2],height_above_map=height,
               tilt_deg=tilt,outside=int(not inside),low=int(inside and height<sim.p['min_height_m']),
               tilted=int(c<np.cos(np.radians(sim.p['max_tilt_deg']))),
               invalid=int(not np.isfinite(sim.d.qpos).all()))
            records.append(frame)
        sim.step=wrapper
        return sim,ground
    atlas.model=traced
    a.out.mkdir()
    reports=[]
    try:
        for row in source:
            if not int(row['failed']):
                continue
            records.clear()
            i=int(row['id'])
            result=atlas.run((i,policy))
            if digest(policy)!=row['sha'] or any(str(v)!=row[k] for k,v in result.items()):
                raise ValueError('Unreproducible stop')
            save(a.out/f'{i}.csv',records)
            summary=dict(id=i,sha=row['sha'],stop=records[-1],maximum_tilt=max(x['tilt_deg'] for x in records),
                         minimum_height=min(x['height_above_map'] for x in records if not x['outside']))
            reports.append(summary)
    finally:
        atlas.model=model
    with (a.out/'causes.json').open('x') as f:
        json.dump(reports,f,indent=2,allow_nan=False)
    print(reports)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('plan','folder','maps','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    inspect(cli.parse_args())
