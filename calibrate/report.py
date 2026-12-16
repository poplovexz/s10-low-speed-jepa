"""Recompute the paired results, verifying controller provenance and matched samples."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from sim import digest
from gait import read
from v7.match import load,save
from accept.audit import evaluate,parse
from accept.matrix import gait
from accept.robust import audit
from calibrate.build import compile_model
from calibrate.delay import summarize


def verify_build(folder):
    model=folder/'policy.onnx'
    new=compile_model(read(folder/'study.toml'))
    if sha256(new.SerializeToString()).hexdigest()!=digest(model):
        raise ValueError('Model does not match source '+str(folder))
    return model


def checked_rows(model,risk,group,key):
    root=model.parent/'results'/group
    with TemporaryDirectory() as scratch:
        temp=Path(scratch)
        (temp/'rows.csv').write_bytes((root/'rows.csv').read_bytes())
        audit(risk,model,key,temp)
        for name in ['pairs.csv','summary.json']:
            if digest(root/name)!=digest(temp/name):
                raise ValueError('Changed paired measurements '+str(root))
    rows=load(root/'rows.csv')
    if not rows or any(int(r['nonfinite']) for r in rows):
        raise ValueError('Empty run or non-finite records')
    return rows


def condition(rows,group):
    cand=rows[::2]
    stock=rows[1::2]
    keys=[k for k in rows[0] if k.startswith('rms_')]
    def arr(k,side=cand):
        return np.array([float(x[k]) for x in side])
    diff=np.array([arr(k)-arr(k,stock) for k in keys])
    excess=np.maximum(diff,0.)
    max_row=int(np.argmax(excess.sum(axis=1)))
    return dict(group=group,sha=cand[0]['sha'],n=len(cand),direction=int(arr('direction_ok').sum()),
           passed=int(arr('passed').sum()),unstable=int(arr('failed').sum()),
           misses=[f"{x['profile']}-{x['axis']}-{x['id']}" for x in cand if not int(x['passed'])],
           over=int((diff>0).sum()),joints=diff.size,most_over=keys[max_row],mean_peak=arr('impact').mean(),
           max_peak=arr('impact').max(),mean_brake=arr('brake').mean(),max_brake=arr('brake').max(),
           peak_heading=arr('yaw_peak_deg').max(),mean_integral=arr('torque_integral').mean(),
           max_integral_ratio=(arr('torque_integral')/arr('torque_integral',stock)).max(),
           mean_rms_excess=excess.sum()/len(cand),max_rms_excess=excess.max(),
           min_speed=arr('actual').min(),max_speed=arr('actual').max(),
           mae=np.abs(arr('err')).mean(),worst_abs=np.abs(arr('err')).max())


def grouped(cases,plan):
    for kind in ['mixed','long']:
        for axis in read(Path(plan['config']))['protocol']['axes']:
            subset=[r for r in cases if r['axis']==axis and (r['profile']=='mixed')==(kind=='mixed')]
            yield condition(subset,kind+'-'+axis)


def validate_sources(study,out):
    risk=read(Path(study['risk']))
    audit_spec=read(Path(study['audit']))
    base=Path(study['base'])
    fixed=checked_rows(base,risk,'robust',digest(base))
    angles=list(summarize(risk,read(Path(study['delay']))))
    save(out/'delay.csv',angles)
    for experiment in study['builds']:
        verify_build(Path(experiment))
    results=[dict(model='base',design='fixed',**r) for r in grouped(fixed,risk)]
    table=[]
    for name,value in study['models'].items():
        f=Path(value)
        model=verify_build(f)
        sig=digest(model)
        views=out/name
        evaluate(f,audit_spec,views)
        gait(f/'results',sig,audit_spec,views)
        main=parse(views/'metrics.json')
        if not main['suite'] or not main['dynamic']:
            raise ValueError('An unqualified replay was included in the primary set')
        for key in ['sdk-nominal','sdk-precision']:
            if main[key]['failures']:
                raise ValueError('SDK test failure')
        if parse(f/'results'/'parity.json')['policy']!=sig:
            raise ValueError('Parity measurement model mismatch')
        details=load(f/'results'/'joint-detail.csv')
        joints=sum(int(x['over']) for x in details)
        if joints!=main['over'] or len(details)!=main['comparisons']:
            raise ValueError('Changed joint-load records')
        axes=main['axes']
        table.append(dict(model=name,sha=sig,**{k:r['actual'] for k,r in axes.items()},
                    standard_over=sum(r['over'] for r in axes.values()),other_over=joints,
                    grouped_over=main['groups_over'],total=len(details),falls=main['falls'],
                    invalid=main['nonfinite']))
        for group,key in [('paired',digest(base)),('robust',sig)]:
            data=checked_rows(model,risk,group,key)
            if group=='paired' and data[1::2]!=fixed[1::2]:
                raise ValueError('Factory traces changed under identical setup')
            results.extend(dict(model=name,design=group,**r) for r in grouped(data,risk))
        root=f/'results'
        for test in ['transfer','challenge','probes/payload','probes/speeds','sdk-precision']:
            file=root/(test+'.csv')
            if file.exists():
                rows=load(file)
                if not rows or any(r['sha']!=sig for r in rows):
                    raise ValueError('Mismatched sample '+str(file))
    save(out/'factory.csv',table)
    save(out/'matched.csv',results)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    args.out.mkdir()
    validate_sources(read(args.study),args.out)
