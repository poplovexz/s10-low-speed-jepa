"""Repeat single-axis low commands on one continuous trajectory with no resets between cycles."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from gait import read
from sim import digest,steps
from v6.fast import Batch
from v7.match import load

def simulate(job):
    cfg,spec,policy,mu,axis,name=job
    p=cfg['protocol']
    study=read(Path(spec['study']))
    risk=read(Path(study['risk']))
    lim=read(Path(risk['limits']))['verification']
    bench=read(Path(risk['bench']))
    sim=Batch(cfg,Path(risk['root'])/cfg['source']['model'],policy)
    sim.setup(Path(risk['physics']),bench['common']['load_n'])
    dt=cfg['runner']['policy_dt']
    j=p['axes'].index(axis)
    cmd=np.eye(len(p['axes']))[j]*p['target']
    zero=np.zeros_like(cmd)
    sim.prepare(mu,[(p['warmup_s'],tuple(zero))])
    labels=[sim.model.actuator(i).name for i in range(sim.model.nu)]
    n=sim.nw
    skip=steps(spec['ignore_s'],dt)
    early=steps(spec['early_s'],dt)
    lo,hi=lim['ratio']
    tag=dict(model=name,sha=digest(policy),mu=mu,axis=axis)
    rows=[]
    torques=[]
    history=[]
    def record(item,stage,values):
        mse=values.mean(0)
        torques.extend(item|dict(stage=stage,joint=joint,seconds=len(values)*dt,rms=np.sqrt(m),
                        integral=m*len(values)*dt)for joint,m in zip(labels,mse,strict=True))
    for k in range(spec['repeats']):
        key=tag|dict(cycle=k+1)
        items=[]
        for value,seconds in [(cmd,spec['walk_s']),(zero,p['stop_s'])]:
            items.append(np.stack([np.concatenate(sim.step(value,True))for _ in range(steps(seconds,dt))]))
        motion,rest=items
        data=np.vstack(items)
        raw_length=data.shape[1]-3*n-sim.model.nu
        valid=motion[skip:]
        yaw=np.unwrap(motion[:,6])-motion[0,6]
        peak=np.degrees(max(abs(yaw)))
        stop_yaw=np.degrees(max(abs(np.unwrap(rest[:,6])-rest[0,6])))
        speed=valid[:,j].mean()
        net=motion[:,j].sum()*dt
        tilt=np.degrees(np.arccos(data[:,7].min().clip(-1,1)))
        bad=not np.isfinite(data).all() or tilt>p['max_tilt_deg'] or data[:,5].min()<p['min_height_m']
        speed_ok=lo<=speed/p['target']<=hi
        heading_ok=axis==spec['turn'] or peak<=lim['max_yaw_deg']
        ok=not bad and speed>0 and net>0 and speed_ok and heading_ok
        hit=slice(raw_length+n,raw_length+2*n)
        rows.append(key|dict(passed=int(ok),failed=int(bad),speed=speed,velocity_sd=valid[:,j].std(),
               net=net,heading=peak,stop_heading=stop_yaw,tilt=tilt,impact=motion[:,hit].max(),
               rest_impact=rest[:,hit].max(),roll_sd=np.degrees(valid[:,10].std()),min_height=data[:,5].min()))
        force=data[:,-sim.model.nu:]
        history.append(force)
        for stage,slice_ in [('start',force[:early]),('walk',force[:len(motion)]),('stop',force[len(motion):])]:
            record(key,stage,slice_)
    record(tag|dict(cycle=0),'total',np.vstack(history))
    return rows,torques


def compare(task):
    job, expected, forces = task
    rows, torque = simulate(job)
    for new, saved in ((rows, expected), (torque, forces)):
        for row, entry in zip(new, saved, strict=True):
            for key, value in row.items():
                if isinstance(value, str):
                    if value != entry[key]:
                        raise ValueError((key, value, entry[key]))
                else:
                    np.testing.assert_allclose(value, float(entry[key]), err_msg=key)
    return len(rows)


def main(args):
    root = Path(__file__).resolve().parent
    spec = read(root / 'test.toml')
    study = read(Path(spec['study']))
    cfg = read(Path(study['config']))
    paths = {digest(path): path for path in (root / 'policy.onnx', Path(spec['stock']))}
    for group in ('standard', 'friction'):
        folder = root / group
        saved = load(folder / 'motion.csv')
        torque = load(folder / 'torque.csv')
        jobs = []
        for sha, path in paths.items():
            conditions = sorted({row['mu'] for row in saved if row['sha'] == sha})
            if not conditions:
                raise ValueError((sha, group))
            for mu in conditions:
                def selected(items):
                    return [row for row in items if row['mu'] == mu and row['sha'] == sha]
                records = selected(saved)
                job = cfg, spec, path, float(mu), study['side_axis'], records[0]['model']
                jobs.append((job, records, selected(torque)))
        with ProcessPoolExecutor(args.workers) as pool:
            print(group, 'reproduced cycles including factory', sum(pool.map(compare, jobs)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--workers', type=int, required=True)
    main(cli.parse_args())
