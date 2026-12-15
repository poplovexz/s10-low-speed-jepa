"""Confirm the recorded histories and report divergence from stock at travel speeds."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from gait import read
from sim import digest


def verify(a):
    cfg=read(a.config)
    p,r=cfg['protocol'],cfg['runner']
    study=read(a.audit)['compare']
    src=cfg['source']
    factory=a.root/src['policy']
    meta=json.loads((a.data/'manifest.json').read_text())
    sha=digest(a.policy)
    if digest(factory)!=src['sha256'] or sha!=meta['policy_sha256']:
        raise ValueError('Unexpected model')
    onnx.checker.check_model(str(a.policy),full_check=True)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=p['threads']
    def net(path):
        return ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    old,new=map(net,(factory,a.policy))
    def infer(policy,obs):
        return policy.run([r['output']],{r['input']:obs[None]})[0][0]
    errors=[]
    for data in sorted(a.data.glob('*.npz')):
        with np.load(data) as d:
            for x,y in zip(d['obs'],d['action'],strict=True):
                errors.append(np.abs(infer(new,x)-y).max())
    tolerance=np.finfo(np.float32).eps
    if not errors or not np.isfinite(errors).all() or max(errors)>tolerance:
        raise ValueError('Trajectory mismatch')
    n=len(p['axes'])
    dim=old.get_inputs()[0].shape[-1]
    rng=np.random.default_rng(study['seed'])
    threshold=read(a.gait)['design']['blend_end']
    diffs=[]
    for _ in range(study['uniform_samples']):
        x=rng.normal(size=dim).astype(np.float32)
        cmd=rng.uniform(-study['max_command'],study['max_command'],n)
        j=rng.integers(n)
        cmd[j]=rng.choice([-1,1])*rng.uniform(threshold,study['max_command'])
        x[2*n:3*n]=cmd
        diffs.append(np.abs(infer(new,x)-infer(old,x)).max())
    result=dict(policy=sha,replayed=len(errors),replay_max=float(max(errors)),
                high_samples=len(diffs),high_changed=int(np.count_nonzero(np.array(diffs)>tolerance)),
                high_max=float(max(diffs)))
    with a.out.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(result)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('config','root','audit','data','policy','gait','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    verify(cli.parse_args())
