"""Audit the frozen, single-policy measurements without running a new simulation."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import onnx

from gait import read
from sim import digest
from v8.report import summarize


def audit(a):
    policy=a.model
    sha=digest(policy)
    cfg=read(a.config)
    axes=cfg['protocol']['axes']
    runner=cfg['runner']
    counts=read(a.rules)['counts']
    suite=read(a.schema)['external']
    onnx.checker.check_model(str(policy),full_check=True)

    def require(test,description):
        if not test:
            raise ValueError(description)

    def table(name,length=None):
        with (a.folder/(name+'.csv')).open(newline='') as f:
            rows=list(csv.DictReader(f))
        require(rows and (length is None or len(rows)==length),name+' row count')
        require(all(r['sha']==sha for r in rows),name+' hash')
        return rows

    def records(name):
        data=json.loads((a.folder/(name+'.json')).read_text())
        require(data['sha']==sha,name+' hash')
        return data['records']

    for name in ('bench','fresh','random'):
        n=counts['fresh' if name=='random' else name]
        rows=table(name,n)
        require({int(r['id']) for r in rows}==set(range(n)),name+' coverage')
        if name=='random':
            start=int(sha,16)
            require({int(r['seed']) for r in rows}==set(range(start,start+n)),'Random seeds')
            spec=read(a.folder/'random.toml')['holdout']
            require(spec['seed']==start and spec['trials']==n,'Random protocol')
        summary=summarize(a.folder/(name+'.csv'),sha)
        saved=table(name+'-summary',len(summary))
        for found,expected in zip(summary,saved,strict=True):
            for field,value in found.items():
                if isinstance(value,float):
                    require(math.isclose(value,float(expected[field])),name+' '+field)
                else:
                    require(str(value)==expected[field],name+' '+field)
        total=next(r for r in summary if r['n']==n)
        print(name,n,total['mean_n'],total['worst_n'],total['failed'],total['nonpositive'])

    spec=read(a.conditions)
    for name in ('atlas','terrain','noise','blind','axes'):
        size=counts.get(name,len(axes)*len(a.modes))
        rows=table(name,size)
        key=name if name in ('atlas','terrain') else 'axes'
        keys=read(a.rules)['groups'][key]
        require(len({tuple(r[k] for k in keys) for r in rows})==size,name+' duplicate')
        if name=='atlas':
            require({int(r['id']) for r in rows}==set(range(size)),'Incomplete atlas')
        if name in ('atlas','terrain'):
            label='finished' if name=='atlas' else 'passed'
            print(name,sum(int(r[label]) for r in rows),size)
        if name in ('noise','blind'):
            seeds=spec['check' if name=='noise' else 'fresh']['seeds']
            require({int(r['seed']) for r in rows}==set(seeds),name+' seeds')
        if name=='axes':
            require({(r['axis'],r['mode']) for r in rows}==
                    {(axis,mode) for axis in axes for mode in a.modes},'Incomplete axis coverage')
    sweep=read(a.sweep)
    points={(axis,float(v)) for axis,speeds in sweep['commands'].items() for v in speeds}
    samples=table('sweep',len(points))
    require({(r['axis'],float(r['target'])) for r in samples}==points and
            all(r['mode']==sweep['mode'] and np.isfinite(float(r['mean'])) for r in samples),
            'Sweep coverage')
    manifest=json.loads((a.folder/'nominal'/'manifest.json').read_text())
    require(manifest['policy_sha256']==sha,'Nominal hash')
    traces=list((a.folder/'nominal').glob('*.npz'))
    require(len(traces)==len(axes)+1,'Expected one stationary and all single-axis traces')
    replay=json.loads((a.folder/'parity.json').read_text())
    with_counts=[]
    for file in traces:
        with np.load(file,allow_pickle=False) as trace:
            with_counts.append(len(trace['obs']))
    require(replay['policy']==sha and replay['replayed']==sum(with_counts),'Replay')
    for name in ('sdk-nominal','sdk-precision'):
        series=table(name,len(traces))
        require(len({r['axis'] for r in series})==len(traces),'Duplicate SDK case')
        print(name,max(float(r['max_speed_delta']) for r in series))

    cases={r['name']:r for r in records('scenarios')}
    dynamic=records('dynamic')['scenarios']
    require(len(cases)==suite['count'] and len({r['name'] for r in dynamic})==suite['profiles'],
            'Incomplete scenario set')
    members=records('groups')
    joints={f'{leg}_{joint}_joint' for leg in runner['legs']
            for joint in runner['limb']+[runner['wheel']]}
    loads=table('joint-load',len(joints)*len(members))
    require({(r['group'],r['joint']) for r in loads}==
            {(name,joint) for name in members for joint in joints},'Missing joint')
    for row in loads:
        ids=members[row['group']]
        n=int(row['n'])
        require(n==len(ids)==len(set(ids)),'Mismatched group')
        j=row['joint']
        rms=math.sqrt(sum(cases[i]['per_joint_rms_nm'][j]**2 for i in ids)/n)
        mean=sum(cases[i]['per_joint_sum_tau2'][j] for i in ids)/n
        require(round(rms,5)==float(row['rms_nm']) and
                round(mean,4)==float(row['mean_sum_tau2']),j+' aggregation')
    print(sha,len(loads),'joint records checked')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('config','model','folder','schema','rules','conditions','sweep'):
        cli.add_argument('--'+key,required=True,type=Path)
    cli.add_argument('--modes',required=True,nargs='+')
    audit(cli.parse_args())
