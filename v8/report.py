"""Summarize one frozen policy. Only measurements from that policy are exported."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

from gait import read
from sim import digest


def save(path,records):
    with path.open('x',newline='',encoding='utf-8') as out:
        writer=csv.DictWriter(out,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load(path):
    return json.loads(path.read_text())


def summarize(inputs,sha):
    entries=defaultdict(list)
    seen=set()
    with inputs.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['sha']!=sha or r['id'] in seen:
                raise ValueError(f'Invalid model or duplicate test in {inputs}')
            seen.add(r['id'])
            entries[r['kind']].append(r)
            entries['total'].append(r)
    rows=[]
    for k,group in entries.items():
        def field(name):
            return np.array([float(x[name]) for x in group])
        peak=field('impact')
        if not np.isfinite(peak).all():
            raise ValueError('Non-finite contact estimate')
        rows.append(dict(sha=sha,section=k,n=len(group),
                         failed=int(field('failed').sum()),
                         nonpositive=int(np.sum(field('vy')*field('cy')<=0)),
                         mean_n=peak.mean(),worst_n=peak.max(),
                         worst_id=group[peak.argmax()]['id'],
                         mae_m_s=np.mean(abs(field('vy')-field('cy'))),
                         speed_sd_m_s=field('sd').mean(),
                         slip_m=field('slide').mean(),
                         yaw_peak_deg=np.degrees(field('peak')).max()))
    return rows


def export(a):
    a.out.mkdir(parents=True,exist_ok=True)
    sha=digest(a.model)
    for file in a.tables:
        report=summarize(file,sha)
        save(a.out/(file.stem+'-summary.csv'),report)
    if a.suite is None:
        return
    cfg=read(a.config)
    r=cfg['runner']
    schema=read(a.schema)['external']
    result=load(a.suite)
    dynamic=load(a.dynamic)
    for data,expected in ((result,schema['count']),(dynamic,schema['profiles'])):
        contract=data['contract']
        if (contract['file_size_bytes']!=a.model.stat().st_size or not contract['contract_ok']
                or Path(contract['policy_path']).name!=a.model.name
                or len(data['scenarios'])!=expected
                or len({s['name'] for s in data['scenarios']})!=expected):
            raise ValueError('Check model file and complete evaluation suite')
    cases={s['name']:s for s in result['scenarios']}
    thermal=result['summary']['thermal_and_smoothness']
    per_joint=[]
    membership={}
    for category,values in thermal.items():
        ids=values['scenario_names']
        if len(ids)!=len(set(ids)) or len(ids)!=values['scenario_count']:
            raise ValueError('Invalid scenario group')
        membership[category]=ids
        measures=values['per_joint_rms_nm']
        if len(measures)!=len(r['legs'])*(len(r['limb'])+1):
            raise ValueError('Incomplete joint data')
        for joint,rms in measures.items():
            integrated=values['per_joint_mean_sum_tau2'][joint]
            raw=np.asarray([cases[i]['per_joint_rms_nm'][joint] for i in ids])
            raw_sum=[cases[i]['per_joint_sum_tau2'][joint] for i in ids]
            if round(float(np.sqrt(sum(v*v for v in raw.tolist())/len(raw))),5)!=rms or round(sum(raw_sum)/len(raw_sum),4)!=integrated:
                raise ValueError(f'Cannot reproduce {category}, {joint}')
            per_joint.append(dict(sha=sha,group=category,n=len(ids),joint=joint,
                                  rms_nm=rms,mean_sum_tau2=integrated))
    save(a.out/'joint-load.csv',per_joint)
    for key,obj in [('groups',membership),('scenarios',result['scenarios']),
                    ('dynamic',dict(summary=dynamic['summary'],scenarios=dynamic['scenarios']))]:
        with (a.out/(key+'.json')).open('x') as f:
            json.dump(dict(sha=sha,records=obj),f,ensure_ascii=False,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','model','out','schema'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--tables',nargs='+',required=True,type=Path)
    p.add_argument('--suite',type=Path)
    p.add_argument('--dynamic',type=Path)
    export(p.parse_args())
