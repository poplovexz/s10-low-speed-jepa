"""Pair each commissioning test with the same unchanged comparison conditions."""
from pathlib import Path
import argparse
from itertools import product
import numpy as np
from v7.match import load,save,group
from gait import read
from sim import digest
from emulation.cross import paths


def grouped_stance(plan,study,records):
    raw=load(records/'stance'/'all.csv')
    cfg=read(Path(study['config']))
    roles={k:digest(v) for k,v in paths(study).items()}
    axes=cfg['protocol']['axes']
    base={x['axis']:x for x in raw if x['role']=='factory' and x['sha']==roles['factory']}
    grouped=group([x for x in raw if x['role']=='candidate'],'width','lean')
    expect=list(product(plan['bias'],plan['lean']))
    if len(raw)!=(len(expect)+1)*len(axes) or set(base)!=set(axes):
        raise ValueError('Incomplete stance grid')
    if {(float(w),float(t)) for w,t in grouped}!=set(expect):
        raise ValueError('Stance grid changed')
    for (w,t),rs in grouped.items():
        if [r['axis'] for r in rs]!=axes or len({r['sha'] for r in rs})!=1:
            raise ValueError('Missing or duplicate command')
        original=(float(w)==0 and float(t)==0)
        if (rs[0]['sha']==roles['candidate'])!=original:
            raise ValueError('Unchanged stance reference mismatch')
        diff=[float(r[k])-float(base[r['axis']][k]) for r in rs for k in r if k.startswith('rms_')]
        if not np.isfinite(diff).all():
            raise ValueError('Nonfinite RMS')
        yield dict(width=w,lean=t,sha=rs[0]['sha'],original=int(original),
                   passed=sum(int(r['passed']) for r in rs),cases=len(rs),
                   higher=int(np.sum(np.array(diff)>0)),joints=len(diff),
                   largest=max(diff),peak=max(float(r['impact']) for r in rs),
                   max_heading=max(float(r['yaw_peak_deg']) for r in rs if r['axis']!=read(Path(study['risk']))['paired']['yaw_axis']))


def grouped_gain(plan,study,records):
    grouped=group(load(records/'gain.csv'),'gain')
    if {float(k[0]) for k in grouped}!=set(plan['scales']):
        raise ValueError('Gain grid changed')
    ref=grouped[str(float(1)),]
    if {r['sha'] for r in ref}!={digest(paths(study)['candidate'])}:
        raise ValueError('Invalid gain reference')
    def totals(rows):
        return sum(float(r['torque_integral']) for r in rows)
    keys=['axis','profile','id','mu','duration','delay','mass','offset','noise','seed','cmd']
    for (scale,),rs in grouped.items():
        if len({r['sha'] for r in rs})!=1:
            raise ValueError('Mixed weights')
        for r,b in zip(rs,ref,strict=True):
            if any(r[k]!=b[k] for k in keys):
                raise ValueError('Unpaired conditions')
        yield dict(scale=scale,sha=rs[0]['sha'],passed=sum(int(r['passed']) for r in rs),cases=len(rs),
                   failed_ids=','.join(r['profile']+'-'+r['id'] for r in rs if not int(r['passed'])),
                   min_speed=min(float(r['actual']) for r in rs),peak=max(float(r['impact']) for r in rs),
                   more_impact=sum(float(r['impact'])>float(b['impact']) for r,b in zip(rs,ref)),
                   total_torque_integral=totals(rs),ratio_to_original=totals(rs)/totals(ref))


def check(folder,out):
    for key, func in [('gain',grouped_gain),('stance',grouped_stance)]:
        plan=read(folder/(key+'.toml'))
        study=read(Path(plan['study']))
        save(out/(key+'.csv'),func(plan,study,folder/'records'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ['folder','out']:
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True)
    check(args.folder,args.out)
