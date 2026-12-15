"""Export numerical results from pinned, unmodified peer evaluations."""
import argparse
import json
from pathlib import Path

from gait import read
from sim import digest
from v7.match import save


def numbers(row):
    return {k:v for k,v in row.items() if isinstance(v,(int,float))}


def export(a):
    opts=read(a.peer)['external']
    names=read(a.rules)['files']
    identifiers={names['candidate']:digest(a.policy),names['peer']:read(a.spec)['peer']['sha'],
                 names['baseline']:read(a.config)['source']['sha256']}
    tables={k:[] for k in ('gates','thermal','peer81','joystick','dynamic-summary','segments')}
    case_names=None
    profiles=None
    for name,sha in identifiers.items():
        meta=dict(policy=name,sha=sha)
        data=json.loads((a.input/(name+'.json')).read_text())
        cases=data['scenarios']
        ordered=[row['name'] for row in cases]
        if case_names is None:
            case_names=ordered
        if ordered!=case_names or len(set(ordered))!=opts['count'] or data['quick']:
            raise ValueError('Invalid evaluation set')
        for rec in cases:
            values={k:rec[k] for k in ('name','group','terrain','axis','stress_tag')}
            tables['peer81'].append({**meta,**values,**numbers(rec)})
        if name==names['baseline']:
            continue
        result=data['comparison']
        if len(result['gates'])!=opts['gates']:
            raise ValueError('Wrong gate count')
        for category in ('gates','info_gates'):
            for key,record in result[category].items():
                tables['gates'].append(dict(**meta,gate=key,required=int(category=='gates'),
                                            passed=int(record['pass'])))
        for group,detail in result['thermal_comparison'].items():
            for joint,values in detail['per_joint'].items():
                tables['thermal'].append(dict(**meta,group=group,joint=joint,
                    group_total_delta_pct=detail['total_sum_tau2_delta_pct'],**numbers(values)))
        joy=json.loads((a.input/(name+'-joy.json')).read_text())
        summary=joy['summary']
        ordered=[r['name'] for r in joy['scenarios']]
        if profiles is None:
            profiles=ordered
        if ordered!=profiles or len(set(ordered))!=opts['profiles']:
            raise ValueError('Wrong joystick tasks')
        tables['dynamic-summary'].append(dict(**meta,**numbers(summary),
            **numbers(summary['estop_100_to_0']),**numbers(summary['circle_slow'])))
        for r in joy['scenarios']:
            tags=dict(**meta,name=r['name'],category=r['category'])
            tables['joystick'].append({**tags,**numbers(r)})
            for index,s in enumerate(r['segments']):
                tables['segments'].append(dict(**tags,index=index,label=s['label'],**numbers(s)))
        if name==names['candidate']:
            if not (result['overall_pass'] and summary['overall_dynamic_pass'] and
                    summary['yaw_startup_kick_pass'] and not data['summary']['total_falls']
                    and not data['summary']['total_nans']):
                raise ValueError('Candidate failed reference checks')
    a.out.mkdir(exist_ok=True,parents=True)
    for key,rows in tables.items():
        fields=dict.fromkeys(k for r in rows for k in r)
        save(a.out/(key+'.csv'),(fields|r for r in rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('input','out','policy','rules','peer','spec','config'):
        parser.add_argument('--'+key,type=Path,required=True)
    export(parser.parse_args())
