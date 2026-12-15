"""Verify the recorded comparisons. Report separate primary checks and diagnostics."""
import argparse
from pathlib import Path
import json
import numpy as np
from gait import read
from sim import digest
from v7.match import load,group,metrics,three,noise,courses,save


def check(ok,why):
    if not ok:
        raise ValueError(why)


def evaluate(a):
    config=read(a.config)
    rules=read(a.rules)
    names=rules['files']
    cur=names['candidate']
    peers=[names[k] for k in ('peer','history')]
    base=names['baseline']
    prior=names['prior']
    rev=rules['review']
    cnt=rules['counts']
    sha=digest(a.model)
    tests=[]
    def report(label,indicator,metric,ours,other,which,larger=False,primary=True):
        passed=ours>other if larger else ours<other
        tests.append(dict(scope=label,metric=metric,versus=which,measured=ours,reference=other,
                          higher_better=int(larger),ahead=int(passed),primary=int(primary),category=indicator))
    def compare(label,source,fields,high=False,primary=True):
        data={r['policy']:r for r in source}
        for peer in peers:
            for k in fields:
                report(label,'matched',k,float(data[cur][k]),float(data[peer][k]),peer,high,primary)
    here=a.folder/'comparison'
    for kind in ('bench','fresh','terrain','atlas','axes','noise','blind'):
        rows=load(here/(kind+'.csv'))
        summary=load(here/(kind+'-summary.csv'))
        our=[r for r in rows if r['policy']==cur]
        check(our and {r['sha'] for r in our}=={sha},kind+' model')
        family={'fresh':'bench','noise':'axes','blind':'axes'}.get(kind,kind)
        fields=rules['groups'][family]
        scenes=group(rows,*fields)
        models={cur,*peers}
        if kind in ('bench','terrain','axes','noise'):
            models.add(prior)
        if kind in ('terrain','atlas'):
            models.add(base)
        for key,values in scenes.items():
            check({r['policy'] for r in values}==models and len(values)==len(models),f'{kind} {key}')
        if family=='bench':
            check(len(our)==cnt[kind] and not any(int(r['failed']) for r in our),kind+' count/fail')
            for (section,),vals in group(rows,'kind').items():
                main=section==rev['section']
                if main:
                    expected=cnt[section] if kind=='bench' else cnt[kind]
                    check(len(vals)==expected*len(models),kind+' matched cases')
                compare(kind+'/'+section,list(metrics(vals)),rev['primary'],primary=main)
            if kind=='bench':
                combined=list(metrics(dict(r,kind=rev['aggregate']) for r in rows))
                compare(kind+'/'+rev['aggregate'],combined,rev['primary'])
        elif kind in ('terrain','atlas'):
            stats=list(courses(rows,base,fields))
            c=next(r for r in stats if r['policy']==cur)
            check(c['n']==cnt[kind] and c['lost']==0 and c['failed']==0,kind+' regressions')
            compare(kind,stats,['finished','crossed'],high=True)
        elif kind=='axes':
            for (mode,),vals in group(rows,'mode').items():
                compare(mode,list(three(vals,config,'local')),['mean_error_pct','lateral_sd'])
                for (axis,),same in group(vals,'axis').items():
                    for r in same:
                        r['deviation']=abs(float(r['mean'])-float(r['target']))
                    compare(mode+'/'+axis,same,['deviation'],primary=False)
        else:
            for (mode,),vals in group(rows,'mode').items():
                stats=list(noise(vals))
                c=next(r for r in stats if r['policy']==cur)
                check(c['positive']==c['n']==cnt[kind],kind+' noise')
                compare(kind+'/'+mode,stats,['mae'])
        check(summary,kind+' summary')
    cross=load(a.folder/'cross394.csv')
    for key,vals in group(cross,'case').items():
        check({r['mode'] for r in vals}=={'factory','candidate','native','handoff'} and len(vals)==4,key)
        check(len({r['initial'] for r in vals})==1 and all(int(r['upright']) for r in vals),key)
        check(len({r['warm'] for r in vals if r['mode']!='native'})==1,key)
        check(all(r['policy']==sha for r in vals if r['mode'] in ('native','handoff')),key)
    n=len(config['protocol']['axes'])
    for label,items in [('nominal',cross[:4*n]),('loaded',cross[4*n:])]:
        check(len(items)==4*n,label)
        for mode in ('native','handoff'):
            def avg(tag):
                return np.mean([float(r['error_pct']) for r in items if r['mode']==tag])
            report('394/'+label,mode,'mean_error_pct',avg(mode),avg('candidate'),names['public'])
    window=load(a.folder/'window.csv')
    check(len(window)==n and all(r['sha']==sha and not int(r['failed']) for r in window),'window')
    report('353','timing only','mean_error_pct',np.mean([float(r['error_pct']) for r in window]),
           rev['window_ref'],'353',primary=False)
    for name in ('return','endurance'):
        rows=[r for r in load(a.folder/(name+'.csv')) if r['policy']=='candidate']
        check(len(rows)==cnt[name] and all(r['sha']==sha and not int(r['failed']) for r in rows),name)
    sdk=load(a.folder/'sdk-nominal.csv')
    # NativeSim and FlatSim have different precision conventions. Keep the original
    # SDK integration check and separately apply the strict tolerance to like inputs.
    legacy=read(a.sdk)['comparison']['speed_tolerance']
    matched=load(a.folder/'sdk-precision.csv')
    axes={'still',*config['protocol']['axes']}
    for rows,tolerance in [(sdk,legacy),(matched,rev['sdk_tolerance'])]:
        check(len(rows)==n+1 and {r['axis'] for r in rows}==axes and
              all(r['sha']==sha and not int(r['failed']) and float(r['max_speed_delta'])<tolerance
                  for r in rows),'SDK')
    check(all(float(r['signal_delta'])<rev['sdk_tolerance'] for r in matched),'SDK outputs')
    print('Mixed precision, then SDK precision',*[max(float(r['max_speed_delta']) for r in rows)
                                                    for rows in (sdk,matched)])
    meta=json.loads((a.folder/'parity.json').read_text())
    check(meta['policy']==sha and meta['replayed']>0 and meta['replay_max']==0,'history replay')
    save(a.out,tests)
    primary=[r for r in tests if r['primary']]
    missed=[r for r in primary if not r['ahead']]
    print('Primary comparisons',len(primary),'missed',len(missed))
    check(not missed,missed)
    from v7.check import verify
    verify(a.folder,rules,sha,read(a.peer)['external'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for opt in ('config','rules','folder','model','out','peer','sdk'):
        p.add_argument('--'+opt,type=Path,required=True)
    evaluate(p.parse_args())
