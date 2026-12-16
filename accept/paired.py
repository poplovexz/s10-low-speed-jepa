"""Prepare a blank vendor measurement sheet and inspect paired temperature records."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import math
from gait import read
from sim import digest
from v7.match import save,load

def metadata(folder,cfg):
    policy=digest(folder/'policy.onnx')
    suite=json.loads((folder/'results'/'screen.json').read_text())
    if suite['sha']!=policy:
        raise ValueError('Model hash mismatch')
    joint_file=load(folder/'results'/'joint-detail.csv')
    joints=list(dict.fromkeys(r['joint'] for r in joint_file))
    if len(joints)!=len(cfg['runner']['legs'])*len(cfg['runner']['action_scale']):
        raise ValueError('Invalid joint set')
    return {'candidate':policy,'factory':cfg['source']['sha256']},joints,suite['axes']


def blank(folder,cfg,out):
    versions,joints,axes=metadata(folder,cfg)
    for segment in ['speed','temperature']:
        rows=[]
        for axis in axes:
            for name,sha in versions.items():
                row=dict(axis=axis,cmd=cfg['protocol']['target'],policy=name,sha=sha,
                         pair_id='',device='',firmware='',surface='',payload='',battery='',ambient_c='',
                         window_s='',status='',raw_trace='',notes='')
                if segment=='temperature':
                    rows.extend(dict(row,joint=j,start_c='',peak_c='',end_c='') for j in joints)
                else:
                    rows.append(dict(row,actual='',dx_m='',dy_m='',yaw_rad='',external_tracking=''))
        save(out/(segment+'.csv'),rows)


def value(r,key):
    x=float(r[key])
    if not math.isfinite(x):
        raise ValueError('Nonfinite measurement')
    return x


def audit(folder,cfg,path,out):
    versions,joints,axes=metadata(folder,cfg)
    completed=defaultdict(dict)
    missing=[]
    for r in load(path):
        if (r['sha']!=versions[r['policy']] or r['axis'] not in axes
                or value(r,'cmd')!=cfg['protocol']['target'] or r['joint'] not in joints):
            raise ValueError('Unexpected model, command or joint')
        if r['status']!='complete':
            missing.append(r)
            continue
        keys=('pair_id','axis','device','firmware','surface','payload','window_s','joint')
        key=tuple(r[k] for k in keys)
        if not all(key) or not r['raw_trace'] or not r['battery'] or not r['ambient_c']:
            raise ValueError('Missing trial provenance')
        if r['policy'] in completed[key]:
            raise ValueError('Duplicate paired trial')
        if value(r,'peak_c')<max(value(r,'start_c'),value(r,'end_c')) or value(r,'window_s')<=0:
            raise ValueError('Inconsistent measurement')
        completed[key][r['policy']]=r
    result=[]
    for key,pair in completed.items():
        if pair.keys()!=versions.keys():
            missing.extend(pair.values())
            continue
        c,b=pair['candidate'],pair['factory']
        def rise(r):
            return value(r,'peak_c')-value(r,'start_c')
        result.append(dict(pair=c['pair_id'],axis=c['axis'],joint=c['joint'],device=c['device'],
             ambient_delta=value(c,'ambient_c')-value(b,'ambient_c'),
             start_delta=value(c,'start_c')-value(b,'start_c'),
             peak_delta=value(c,'peak_c')-value(b,'peak_c'),rise_delta=rise(c)-rise(b),
             end_delta=value(c,'end_c')-value(b,'end_c'),
             candidate_trace=c['raw_trace'],factory_trace=b['raw_trace']))
    if missing:
        save(out/'missing.csv',missing)
    if result:
        save(out/'paired.csv',result)
    print(f'Paired joint readings {len(result)}, incomplete or unpaired records {len(missing)}')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for arg in ('folder','config','out'):
        cli.add_argument('--'+arg,required=True,type=Path)
    cli.add_argument('--records',type=Path)
    a=cli.parse_args()
    a.out.mkdir(parents=True)
    if a.records:
        audit(a.folder,read(a.config),a.records,a.out)
    else:
        blank(a.folder,read(a.config),a.out)
