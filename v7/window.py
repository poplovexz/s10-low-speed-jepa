"""Rerun the published timing window and record all joint RMS values for +Y."""
import argparse
import json
from pathlib import Path
import numpy as np
from gait import read
from sim import FlatSim, steps, metrics, cases, digest
from v7.match import load,save


def joints(folder,label,expected,cfg):
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['policy_sha256']!=expected or manifest['config']['runner']!=cfg['runner']:
        raise ValueError(f'Wrong inputs for {label}')
    r,p=cfg['runner'],cfg['protocol']
    n=steps(p['command_s'],r['policy_dt'])
    row,=[row for row in load(folder/'metrics.csv') if row['axis']=='Y' and float(row['command'])==p['target']]
    with np.load(folder/(row['id']+'.npz')) as data:
        rms=np.sqrt(data['tau2'][:n].mean(0))
    names=[leg+'_'+joint for leg in r['legs'] for joint in [*r['limb'],r['wheel']]]
    return dict(policy=label,sha=expected,**dict(zip(names,rms,strict=True)))


def run(a):
    rules=read(a.rules)
    cfg=read(a.config)
    names=rules['files']
    sha=digest(a.policy)
    a.out.mkdir(exist_ok=True,parents=True)
    rows=[joints(a.factory,names['baseline'],cfg['source']['sha256'],cfg),
          joints(a.prior_traces,names['prior'],digest(a.prior),cfg),
          joints(a.nominal,names['candidate'],sha,cfg)]
    save(a.out/'joint-rms.csv',rows)
    p=cfg['protocol']
    p.update(rules['window'])
    sim=FlatSim(cfg,a.root/cfg['source']['model'],a.policy)
    fields=dict(zip(p['axes'],('vx','vy','wz'),strict=True))
    results=[]
    for mu,axis,command in cases(p,True):
        if axis not in fields:
            continue
        values=metrics(sim.episode(mu,command),cfg)
        err=abs(values[fields[axis]]/p['target']-1)
        results.append(dict(policy=names['candidate'],sha=sha,axis=axis,mu=mu,target=p['target'],
                            **rules['window'],**values,error_pct=err*100))
    save(a.out/'window.csv',results)
    print('Mean absolute relative error (%)',np.mean([r['error_pct'] for r in results]))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('rules','config','root','policy','prior','factory','nominal','prior-traces','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    run(cli.parse_args())
