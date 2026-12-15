"""Use 394's unmodified simulator, SDK assets and physical conditions.
Run in the peer checkout. Default test uses the candidate from reset.
Shared warm start is a separate handoff diagnostic, not the deployed policy.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys
import tomllib
import numpy as np
import onnxruntime as ort


def init(a):
    global upstream, model, settings, spec, sha
    sys.path.insert(0,str(Path.cwd()))
    sys.argv=[sys.argv[0],str(a.sdk)]
    import run
    upstream=run
    spec=tomllib.loads(a.settings.read_text())
    settings=spec['long']
    sha=hashlib.sha256(a.policy.read_bytes()).hexdigest()
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=a.threads
    model=ort.InferenceSession(str(a.policy),opt,providers=['CPUExecutionProvider'])


def simulate(job):
    idx,mode=job
    case=upstream.SCENARIOS[idx]
    p=upstream.p
    command=np.array(case['command'])
    axis=np.argmax(np.abs(command))
    target=command[axis]
    if mode in ('factory','candidate'):
        ref=upstream.evaluate(idx,None,mode)
        if ref['mismatch']:
            raise ValueError('Packet mismatch')
        initial,warm=ref['initial'],ref['warm']
        mean,sd=ref['mean'],ref['std']
        upright,power,rms=ref['upright'],ref['power'],ref['rms']
    else:
        def infer(obs,t):
            if mode=='handoff' and t<settings['warm']:
                return p.stock(obs)
            return model.run(None,{model.get_inputs()[0].name:obs[None]})[0][0]
        info,trace=p.simulate(p.model,None,case['command'],actor=infer,physics=case['physics'],
                          duration=settings['warm']+settings['duration'],timestep=spec['cross']['dt'])
        valid=trace[trace[:,0]>=settings['warm']+settings['exclude'],1:1+len(command)]
        mean,sd=valid.mean(0),valid.std(0)
        initial,warm=info['initial_physical_sha256'],info['activation_hash']
        upright=not info['fall_detected']
        power=info['mechanical_power_abs_physics_mean_w']
        rms=max(info['joint_torque_physics_rms_nm'])
    return dict(case=idx,mode=mode,axis=spec['cross']['axes'][axis],target=target,mean=mean[axis],
                error_pct=abs(mean[axis]/target-1)*100,sd=sd[axis],yaw_sd=sd[-1],
                power_w=power,rms_nm=rms,upright=int(upright),initial=initial,warm=warm,
                policy=sha if mode in ('native','handoff') else mode)


def main(a):
    spec=tomllib.loads(a.settings.read_text())['cross']
    tasks=[(idx,mode) for idx in spec['cases'] for mode in a.modes]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a,)) as pool:
        for j,row in enumerate(pool.map(simulate,tasks)):
            if not j:
                writer=csv.DictWriter(sys.stdout,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for label in ('settings','policy','sdk'):
        parser.add_argument('--'+label,required=True,type=Path)
    for label in ('workers','threads'):
        parser.add_argument('--'+label,required=True,type=int)
    parser.add_argument('--modes',required=True,nargs='+',choices=['native','handoff','factory','candidate'])
    main(parser.parse_args())
