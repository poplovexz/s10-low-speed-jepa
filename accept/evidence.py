"""Audit provenance and compute signed differences. Does not certify a physical test."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from gait import read
from sim import digest
from v7.match import load,save
from accept.paired import metadata,value,audit

BASE=['pair_id','device','firmware','surface','payload','window_s']
TRACK={'X':'dx_m','Y':'dy_m','Yaw':'yaw_rad'}


def forms(folder,cfg,dest):
    versions,_,_=metadata(folder,cfg)
    rows=[]
    for kind in ['obstacle','gait']:
        for policy,sha in versions.items():
            details={k:'' for k in BASE}
            rows.append(dict(kind=kind,policy=policy,sha=sha,**details,condition='',status='',
                            battery='',ambient_c='',raw_trace='',video='',reviewer='',
                            completed='',smoothness='',appearance='',comment=''))
    save(dest/'course.csv',rows)


def source(row,key,folder):
    entry=Path(row[key])
    root=folder.resolve()
    file=(root/entry).resolve()
    if not file.is_relative_to(root) or not file.is_file() or not file.stat().st_size:
        raise ValueError('Missing local evidence for '+key)
    return digest(file)


def inspect(folder,cfg,inputs,out):
    versions,joints,axes=metadata(folder,cfg)
    history=[]
    detail=[]
    seen=defaultdict(set)
    missing=[]
    for name in ['speed','temperature','course']:
        tables=defaultdict(dict)
        for n,row in enumerate(load(inputs/(name+'.csv')),start=2):
            tag=row['policy']
            if tag not in versions or row['sha']!=versions[tag]:
                raise ValueError('Unexpected policy')
            kind=row['kind'] if name=='course' else name
            label=row['condition'] if name=='course' else row['axis']
            if name=='course' and kind not in ['obstacle','gait']:
                raise ValueError('Unknown course type')
            if name!='course' and (label not in axes or value(row,'cmd')!=cfg['protocol']['target']):
                raise ValueError('Invalid command or axis')
            note=dict(sheet=name,line=n,kind=kind,label=label,policy=tag,reason=row['status'] or 'blank')
            if row['status']!='complete':
                missing.append(note)
                continue
            common=tuple(row[k].strip() for k in BASE)
            if not all(common) or not label or not row['battery'] or value(row,'window_s')<=0:
                raise ValueError('Missing conditions')
            value(row,'ambient_c')
            evidence=['raw_trace']
            if name=='course':
                evidence.append('video')
                if not row['reviewer']:
                    raise ValueError('Course review required')
                if kind=='obstacle' and row['completed'] not in ['yes','no']:
                    raise ValueError('Missing obstacle result')
                if kind=='gait' and not (row['smoothness'] and row['appearance']):
                    raise ValueError('Missing gait review')
            if name=='speed':
                evidence.append('external_tracking')
                for field in [*TRACK.values(),'actual']:
                    value(row,field)
            for k in evidence:
                history.append(dict(sheet=name,line=n,field=k,file=row[k],sha=source(row,k,inputs)))
            key=(kind,label,row.get('joint',''),*common)
            if tag in tables[key]:
                raise ValueError('Duplicate paired row')
            tables[key][tag]=(row,note)
        for key,pair in tables.items():
            kind,label,joint,*common=key
            if pair.keys()!=versions.keys():
                for _,note in pair.values():
                    missing.append(note|{'reason':'unpaired'})
                continue
            c,b=pair['candidate'][0],pair['factory'][0]
            seen[kind,label,tuple(common)].add(joint)
            if name=='speed':
                actual=value(c,'actual')
                target=value(c,'cmd')
                ref=axes[label]['actual']
                travel=value(c,TRACK[label])
                detail.append(dict(pair_id=c['pair_id'],axis=label,cmd=target,
                     candidate=actual,factory=value(b,'actual'),signed_motion=travel,
                     direction_ok=int(actual>0 and travel>0),simulated=ref,
                     measured_minus_sim=actual-ref,tracking_error_change=abs(actual-target)-abs(ref-target)))
        if name=='temperature':
            audit(folder,cfg,inputs/'temperature.csv',out)
    for (kind,label,common),set_ in seen.items():
        if kind=='temperature':
            for joint in set(joints)-set_:
                missing.append(dict(sheet=kind,line='',kind=kind,label=label,policy='',
                                  reason='Missing joint in '+common[0]+': '+joint))
    if history:
        save(out/'evidence.csv',history)
    if detail:
        save(out/'directions.csv',detail)
    if missing:
        save(out/'unresolved.csv',missing)
    summary={'policies':versions,'unresolved_rows':len(missing),'direction_pairs':len(detail),
        'positive_pairs':sum(r['direction_ok'] for r in detail),
        'axes_with_motion':sorted({r['axis'] for r in detail if r['direction_ok']}),
        'axes_with_temperature':sorted({k[1] for k,v in seen.items() if k[0]=='temperature' and v==set(joints)}),
        'obstacle_pairs':sum(k[0]=='obstacle' for k in seen),'gait_pairs':sum(k[0]=='gait' for k in seen),
        'official_review':'required'}
    with (out/'evidence.json').open('x') as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    return summary


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ['config','folder','out']:
        cli.add_argument('--'+name,required=True,type=Path)
    cli.add_argument('--records',type=Path)
    args=cli.parse_args()
    config=read(args.config)
    if args.records:
        args.out.mkdir(parents=True)
        print(inspect(args.folder,config,args.records,args.out))
    else:
        forms(args.folder,config,args.out)
