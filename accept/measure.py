"""Cross-check one frozen export with its paired factory and dynamic replays."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as Args
import numpy as np
from gait import read
from sim import digest
from v7.match import load,save
from v8.report import export


def read_json(path):
    return json.loads(path.read_text())


def reduce_runs(model,copy,suite,joystick,folder,cfg,schema,stock):
    if digest(model)!=digest(copy):
        raise ValueError('External replay used different weights')
    primary=read_json(suite)
    dynamic=read_json(joystick)
    if primary['quick'] or primary['env'] is None:
        raise ValueError('Incomplete suite')
    folder.mkdir(parents=True,exist_ok=True)
    export(Args(config=cfg,model=copy,schema=schema,out=folder,tables=[],suite=suite,dynamic=joystick))
    reference={r['name']:r for r in read_json(stock)['scenarios']}
    details=[]
    for result in primary['scenarios']:
        name=result['name']
        factory=reference[name]
        for key in ['cmd','terrain','duration_s','ss_window_s','stress_tag']:
            if result[key]!=factory[key]:
                raise ValueError('Scenario mismatch: '+name)
        for joint,rms in result['per_joint_rms_nm'].items():
            energy=result['per_joint_sum_tau2'][joint]
            ref=factory['per_joint_rms_nm'][joint]
            integral=factory['per_joint_sum_tau2'][joint]
            details.append(dict(case=name,joint=joint,rms=rms,base_rms=ref,integral=energy,
                                base_integral=integral,over=int(rms>ref or energy>integral)))
    save(folder/'joint-detail.csv',details)
    protocol=read(cfg)['protocol']
    axes={}
    scenarios=primary['scenarios']
    for axis,name in enumerate(protocol['axes']):
        cmd=np.eye(len(protocol['axes']))[axis]*protocol['target']
        row,=[r for r in scenarios if r['group']=='low_speed' and np.array_equal(r['cmd'],cmd)]
        rows=[r for r in details if r['case']==row['name']]
        ratio=max(r['rms']/r['base_rms'] for r in rows)
        axes[name]=dict(actual=row['primary_actual'],dyaw=row['dyaw_deg'],joints=len(rows),
                        over=sum(r['over'] for r in rows),max_rms_ratio=ratio)
    gates=primary['comparison']
    summary=dynamic['summary']
    out=dict(sha=digest(model),axes=axes,profiles=len(scenarios),
             passes={k:x['pass'] for k,x in gates['gates'].items()},
             suite=bool(gates['overall_pass']),dynamic=summary['overall_dynamic_pass'],
             smooth=summary['startup_all6_smooth_pass'],kick=summary['max_yaw_peak_250ms_rad_s'],
             profiles_dynamic=summary['total_scenarios'],comparisons=len(details),
             over=sum(r['over'] for r in details),
             falls=primary['summary']['total_falls']+summary['total_falls'],
             nonfinite=primary['summary']['total_nans']+summary['total_nans'])
    with (folder/'screen.json').open('x') as f:
        json.dump(out,f,indent=2)
    print(model,out['suite'],out['dynamic'],out['over'],
          [(k,v['actual'],v['over']) for k,v in axes.items()])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('model','copy','suite','joystick','folder','cfg','schema','stock'):
        parser.add_argument('--'+key,required=True,type=Path)
    reduce_runs(**vars(parser.parse_args()))
