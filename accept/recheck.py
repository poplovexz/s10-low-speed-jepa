"""Recompute the archived reports without reusing tests from another graph."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from gait import read
from sim import digest
from v7.match import load
from accept.audit import evaluate,parse
from accept.matrix import report
from accept.selfcheck import check
from accept.robust import audit
from accept.evidence import inspect


def require_same(left,right):
    if digest(left)!=digest(right):
        raise ValueError(f'Mismatched diagnostic {right}')


def verify(folder,plan,risk):
    target=folder/'policy.onnx'
    sha=digest(target)
    cfg=read(Path(plan['config']))
    check(folder,cfg)
    root=folder/'results'
    with TemporaryDirectory() as folder_name:
        tmp=Path(folder_name)
        out=tmp/'audit'
        evaluate(folder,plan,out)
        report(folder,plan,out)
        for file in out.iterdir():
            require_same(file,folder/'audit'/file.name)
        for group in ['robust','paired']:
            original=root/group
            if not original.is_dir():
                continue
            copy=tmp/group
            copy.mkdir()
            (copy/'rows.csv').write_bytes((original/'rows.csv').read_bytes())
            seed=parse(original/'summary.json')['key']
            if group=='robust' and seed!=sha:
                raise ValueError('Mismatched challenge seed')
            audit(risk,target,seed,copy)
            for name in ['pairs.csv','summary.json']:
                require_same(copy/name,original/name)
        evidence=tmp/'physical'
        evidence.mkdir()
        inspected=inspect(folder,cfg,folder/'hardware',evidence)
        if inspected['direction_pairs'] or inspected['axes_with_temperature']:
            raise ValueError('Expected empty templates')
        require_same(evidence/'evidence.json',folder/'unmeasured'/'evidence.json')
    for name in ['transfer','sdk-precision','sdk-nominal']:
        rows=load(root/(name+'.csv'))
        if not rows or any(r['sha']!=sha for r in rows):
            raise ValueError('Replays do not match export')
    if parse(root/'parity.json')['policy']!=sha:
        raise ValueError('Nominal replay mismatch')
    if not all((root/link).stat().st_size for link in ['axes.mp4','paired.mp4','axes.png']):
        raise ValueError('Missing media')
    print('Verified measurements, asset presence and model',sha)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for field in ['folder','plan','risk']:
        cli.add_argument('--'+field,required=True,type=Path)
    args=cli.parse_args()
    verify(args.folder,read(args.plan),read(args.risk))
