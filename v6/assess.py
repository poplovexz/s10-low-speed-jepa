"""Summaries from the paired trials and the independent Python nominal traces."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(folder,old,new,prior):
    paired=read(folder/'paired.csv')
    models={sha(old):'V5',sha(new):'V6'}
    summaries=[]
    for kind in dict.fromkeys(r['kind'] for r in paired):
        ref=None
        for key,label in models.items():
            rows=[r for r in paired if r['sha']==key and r['kind']==kind]
            ids=[r['id'] for r in rows]
            if not ids or len(set(ids))!=len(ids) or (ref is not None and ids!=ref):
                raise ValueError('Unmatched trials')
            ref=ids
            def col(k):
                return np.array([float(r[k]) for r in rows])
            error=abs(col('vy')-col('cy'))
            summaries.append(dict(group=kind,version=label,count=len(ids),failures=int(col('failed').sum()),
                wrong=int((col('vy')*col('cy')<=0).sum()),mean_vy=col('vy').mean(),
                min_vy=col('vy').min(),max_vy=col('vy').max(),mae=error.mean(),worst_error=error.max(),
                avg_slip_mm=col('slide').mean()*1000,worst_slip_mm=col('slide').max()*1000,
                avg_sd=col('sd').mean(),mean_peak_deg=np.degrees(col('peak')).mean(),
                max_peak_deg=np.degrees(col('peak')).max(),max_load_n=col('impact').max(),
                max_torque_rms=col('rms').max()))
    write(folder/'summary.csv',summaries)
    rows=[]
    joints=[]
    for label,base in [('factory',folder/'factory'),('V5',prior),('V6',folder/'nominal')]:
        meta=json.loads((base/'manifest.json').read_text())
        cfg=meta['config']
        p,r=cfg['protocol'],cfg['runner']
        dt=r['policy_dt']
        n=round(p['command_s']/dt)
        start=round(p['exclude_s']/dt)
        if label!='factory' and models[meta['policy_sha256']]!=label:
            raise ValueError(label)
        contact=read(folder/'contact.csv')
        wheels=[row for row in contact if row['policy']==label and float(row['mu'])==p['nominal_mu']
                and float(row['command'])==p['target']]
        details=next(row for row in read(base/'metrics.csv') if row['axis']=='Y')
        data=np.load(base/(details['id']+'.npz'))
        motion=data['motion'][start:n]
        obs=data['obs'][start:n]
        roll=np.arctan2(-obs[:,len(p['axes'])+1],-obs[:,2*len(p['axes'])-1])
        rms=np.sqrt(data['tau2'][:n].mean(0))
        names=[leg+'_'+j for leg in r['legs'] for j in [*r['limb'],r['wheel']]]
        joints.append(dict(version=label,**dict(zip(names,rms,strict=True))))
        rows.append(dict(version=label,vy=details['vy'],sd=motion[:,1].std(),
            max_loaded_slip_mm=max(float(w['lateral_travel_m']) for w in wheels)*1000,
            peak_n=max(float(w['peak_load_n']) for w in wheels),
            dx_mm=float(details['dx'])*1000,dy_mm=float(details['dy'])*1000,
            yaw_peak_deg=np.degrees(float(details['max_abs_yaw'])),
            stop_mm=float(details['stop_drift'])*1000,roll_std_deg=np.degrees(roll.std()),
            roll_rate_sd=obs[:,0].std()/r['omega_scale'],pitch_rate_sd=obs[:,1].std()/r['omega_scale'],
            yaw_rate_sd=obs[:,2].std()/r['omega_scale'],z_sd_mm=data['pose'][start:n,3].std()*1000,
            max_rms_nm=rms.max(),torque_sq_s=details['torque_sq_s'],action_change=details['action_change']))
    write(folder/'nominal-summary.csv',rows)
    write(folder/'joint-rms.csv',joints)
    terrain=read(folder/'terrain.csv')
    ordered=[cfg['source']['sha256'],*models.keys()]
    grouping={}
    for row in terrain:
        key=tuple(row[k] for k in ('terrain','parameter','mu','command'))
        grouping.setdefault(key,{})[row['sha']]=int(row['passed'])
    if len(terrain)!=len(grouping)*len(ordered):
        raise ValueError('Duplicate terrain trials')
    table=[]
    for k in dict.fromkeys(x[0] for x in grouping):
        g=np.array([[d[sha] for sha in ordered] for name,d in grouping.items() if name[0]==k])
        table.append(dict(course=k,count=len(g),factory=g[:,0].sum(),V5=g[:,1].sum(),V6=g[:,2].sum(),
                          lost=((g[:,0]>g[:,2])).sum(),gained=((g[:,0]<g[:,2])).sum()))
    write(folder/'terrain-summary.csv',table)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for field in ('folder','old','new','prior'):
        p.add_argument('--'+field,type=Path,required=True)
    opts=p.parse_args()
    summary(**vars(opts))
