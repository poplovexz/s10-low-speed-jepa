"""Audit matched conditions and summarize signed changes without inferring real-world odds."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sim import digest
from gait import read
from v7.match import load,save
from v91.stress import conditions


def fields(rows,k):
    return np.array([float(x[k]) for x in rows])


def pair(rows,weights,keys):
    table=defaultdict(dict)
    for r in rows:
        if r['sha'] not in weights:
            continue
        id_=r['id']
        if r['sha'] in table[id_]:
            raise ValueError(f'Duplicate {id_}')
        table[id_][r['sha']]=r
    if set(map(int,table))!=set(range(len(table))) or not table:
        raise ValueError('Missing or incorrect IDs')
    for i in range(len(table)):
        group=table[str(i)]
        if set(group)!=set(weights):
            raise ValueError(f'Unpaired policies at {i}')
        entries=tuple(group[sha] for sha in weights)
        if any(r[k]!=entries[0][k] for k in keys for r in entries[1:]):
            raise ValueError(f'Unmatched scenarios at {i}')
        yield entries


def assess(rows,lim):
    ratio=fields(rows,'vy')/fields(rows,'cy')
    yaws=np.degrees(fields(rows,'peak')) if 'peak' in rows[0] else fields(rows,'yaw_deg')
    lo,hi=lim['ratio']
    fail=fields(rows,'failed')!=0
    velocity=(ratio>=lo)&(ratio<=hi)
    passed=velocity & ~fail & (yaws<=lim['max_yaw_deg'])
    if 'passed' in rows[0] and not np.array_equal(passed,fields(rows,'passed')):
        raise ValueError('Conflicting decisions')
    peak=fields(rows,'impact')
    data=dict(n=len(rows),passed=int(sum(passed)),speed_ok=int(sum(velocity)),failed=int(fail.sum()),
              worst_yaw=float(yaws.max()),yaw_excess=int(sum(yaws>lim['max_yaw_deg'])),
              mae=float(abs(fields(rows,'cy')-fields(rows,'vy')).mean()),
              mean_N=float(peak.mean()),p95_N=float(np.quantile(peak,lim['quantile'])),
              worst_N=float(peak.max()),mean_slide=float(fields(rows,'slide').mean()),
              mean_force_slip=float(fields(rows,'force_slip').mean()),
              missed=[int(r['id']) for r,ok in zip(rows,passed) if not ok])
    if 'tau2' in rows[0]:
        for k in ('tau2','peak_rms','brake_peak','progress','tau2_m','slide_m'):
            valid=[r for r in rows if r[k]!='']
            data['mean_'+k]=float(fields(valid,k).mean()) if valid else None
        data['nonpositive_progress']=int(sum(fields(rows,'progress')<=0))
    return data


def groups(pairs,field,lim):
    return {str(t):[assess([group[j] for group in pairs if t=='total' or group[j][field]==t],lim)
                    for j in range(len(pairs[0]))] for t in ['total',*sorted({x[0][field] for x in pairs})]}


def analyze(a):
    d=a.folder
    settings=read(a.study)
    lim=settings['verification']
    weights=[digest(a.parent),digest(a.candidate)]
    pairs=list(pair(load(d/'stress.csv'),weights,['cy','seed','kind',*settings['nominal']]))
    anchors={}
    for (old,new),(cmd,name,env,seed) in zip(pairs,conditions(settings,a.candidate),strict=True):
        if (float(old['cy']),old['kind'],int(old['seed']))!=(cmd,name,seed) or any(
                float(old[k])!=v for k,v in env.items()):
            raise ValueError('Scenario differs from frozen test matrix')
        if name=='nominal':
            anchors[old['cy']]=(old,new)
    metrics=('vy','abs_error','yaw_deg','impact','brake_peak','tau2','peak_rms','slide','progress')
    shifts=[]
    for x,y in pairs:
        row={k:y[k] for k in ('id','cy','kind',*settings['nominal'])}
        for key in metrics:
            for side,ref in zip(('parent','candidate'),(x,y)):
                row[side+'_'+key]=float(ref[key])
            row['delta_policy_'+key]=float(y[key])-float(x[key])
            row['delta_environment_'+key]=float(y[key])-float(anchors[y['cy']][1][key])
        shifts.append(row)
    res=dict(sha=weights,stress=groups(pairs,'cy',lim),
             combined=groups([g for g in pairs if g[0]['kind']=='combined'],'cy',lim))
    shared=('kind','mu','mass','offset','delay','noise','seed','cx','cy','cw','duration')
    for phase in ('old','new'):
        rows=load(d/(phase+'.csv'))
        if phase=='old':
            rows+=[r for r in load(a.parent.parent/'results'/'challenge.csv') if r['sha']==weights[0]]
        cp=list(pair(rows,weights,shared))
        suite=read(a.challenge)['suite']
        expected={k:len(s['direction'])*len(s['delay'])*s['reps'] for k,s in suite.items()}
        if {k:sum(x['kind']==k for x,y in cp) for k in expected}!=expected or len(cp)!=sum(expected.values()):
            raise ValueError(f'Incomplete {phase} challenge')
        res[phase]=groups(cp,'kind',lim)
    save(d/'changes.csv',shifts)
    with (d/'audit.json').open('x') as stream:
        json.dump(res,stream,indent=2,allow_nan=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for field in ('parent','candidate','folder','study','challenge'):
        cli.add_argument('--'+field,required=True,type=Path)
    analyze(cli.parse_args())
