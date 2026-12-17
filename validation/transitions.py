"""Replay lateral braking and two-second zero-command interruptions offline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
from pathlib import Path
from zipfile import ZipFile

import mujoco as mj
import numpy as np

from accept.robust import simulator
from gait import read
from sim import digest, steps
from v7.match import load
from verify import Perturbed

ROOT = Path(__file__).resolve().parent


def initial(source, index):
    with ZipFile(ROOT / 'entries.zip') as archive:
        data = archive.read(f'{source}/{index}.npz')
    with np.load(io.BytesIO(data), allow_pickle=False) as snapshot:
        return dict(snapshot)


def recover(sim, state):
    sim.prev = state['prev'].copy()
    sim.tick = int(state['tick'])
    mj.mj_setState(sim.model, sim.d, state['state'], mj.mjtState.mjSTATE_INTEGRATION)
    if isinstance(sim.net, Perturbed):
        sim.net.buffer = list(state['buffer'].copy())
        sim.net.rng.bit_generator.state = json.loads(str(state['rng']))


def evaluate(sim, zero, dt, p, rule, limits):
    rows,stats=map(np.asarray,zip(*(sim.step(zero,True)for _ in range(steps(p['stop_s'],dt)))))
    yaw=np.degrees(np.unwrap(rows[:,6])-rows[0,6])
    drift=np.linalg.norm(rows[:,3:5]-rows[0,3:5],axis=1)
    vel=np.linalg.norm(rows[:,:2],axis=1)
    moving=np.flatnonzero((vel>rule['linear'])|(abs(rows[:,2])>rule['angular']))
    height=min(rows[:,5])
    tilt=np.degrees(np.arccos(rows[:,7].min().clip(-1,1)))
    bad=not np.isfinite(rows).all() or not np.isfinite(stats).all()
    bad=bad or height<p['min_height_m'] or tilt>p['max_tilt_deg']
    peak=max(abs(yaw))
    ok=not bad and peak<=limits['max_yaw_deg']
    n=sim.nw
    return dict(ok=int(ok),failed=int(bad),peak=peak,yaw=yaw[-1],drift=max(drift),end=drift[-1],
        tilt=tilt,height=height,settle=(moving[-1]+1)*dt if len(moving)else 0.,
        end_speed=vel[-1],end_spin=rows[-1,2],impact=stats[:,n:2*n].max(),
        rms=np.sqrt(stats[:,3*n:].mean(0).max()),total=stats[:,3*n:].mean(0).sum())


def check(job):
    group, row = job
    rule = read(ROOT / 'test.toml')
    study = read(Path(rule['study']))
    cfg = read(Path(study['config']))
    p, dt = cfg['protocol'], cfg['runner']['policy_dt']
    risk = read(Path(study['risk']))
    limits = read(Path(risk['limits']))['verification']
    state = None
    if group == 'interrupt' or int(row['cached']):
        state = initial(row['source'], row['id'])
        expected = rule['history_sha'] if group == 'interrupt' else row['base']
        if str(state['sha']) != expected:
            raise ValueError('Entry state identity changed')
        case = json.loads(str(state['case']))
    else:
        case = row
    env = {k: float(case[k]) for k in ('mass', 'offset', 'noise', 'kd')}
    env.update(delay=int(case['delay']), seed=int(case['seed']),
               inertia_scale=float(case['scale']), kp=1., yaw_bias=0.)
    sim = simulator(cfg, risk, ROOT / 'policy.onnx', env)
    sim.reset(float(case['mu']))
    direction = np.eye(len(p['axes']))[p['axes'].index(study['side_axis'])]
    zero = np.zeros_like(direction)
    cmd = direction * float(case['cy'])
    if state is None:
        for duration, value in [(p['warmup_s'], zero), (float(case['pre_s']), direction * float(case['pre_y']))]:
            for _ in range(steps(duration, dt)):
                sim.step(value)
    else:
        recover(sim, state)
    if group == 'interrupt':
        for _ in range(steps(float(row['at']), dt)):
            sim.step(cmd)
        result = evaluate(sim, zero, dt, p, rule, limits)
    else:
        bench = read(Path(risk['bench']))
        cut = read(Path(bench['brake_holdout']['sequence']))['cycle']['exclude']
        result = sim.measure(cmd, float(case['duration']), cut)
        stop = sim.measure(zero, p['stop_s'], 0.)
        bad = any(x['height'] < p['min_height_m'] or np.degrees(x['tilt']) > p['max_tilt_deg']
                  or not np.isfinite(list(x.values())).all() for x in (result, stop))
        ratio = result['vy'] / float(case['cy'])
        lo, hi = limits['ratio']
        wrong = ratio <= 0 or result['dy'] <= 0
        heading = np.degrees(result['peak'])
        passed = lo <= ratio <= hi and not wrong and not bad and heading <= limits['max_yaw_deg']
        result.update(heading=heading, failed=int(bad), wrong=int(wrong), passed=int(passed),
                      stop_y=stop['dy'], stop_x=stop['dx'], stop_peak=stop['peak'], stop_slide=stop['slide'])
    for key, value in result.items():
        np.testing.assert_allclose(value, float(row[key]), err_msg=str((group, row['id'], key)))
    return result['ok' if group == 'interrupt' else 'passed']


def main(args):
    sha = digest(ROOT / 'policy.onnx')
    for group in ('priority', 'additional', 'interrupt'):
        name = 'samples.csv' if group == 'interrupt' else 'cases.csv'
        tasks = [(group, row) for row in load(ROOT / group / name) if row['sha'] == sha]
        summary, = [r for r in load(ROOT / group / 'summary.csv') if r['sha'] == sha]
        if not tasks or len(tasks) != int(summary['n']):
            raise ValueError(group)
        with ProcessPoolExecutor(args.workers) as pool:
            matched = sum(pool.map(check, tasks))
        if matched != int(summary['ok']):
            raise ValueError(group)
        print(group, matched, '/', len(tasks), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--workers', type=int, required=True)
    main(cli.parse_args())
