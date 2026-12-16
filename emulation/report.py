"""Check the two C++ controller builds against complete independent MuJoCo logs."""
from pathlib import Path
import argparse
import json
import numpy as np
from emulation.cross import cases, paths
from gait import read
from sim import steps, digest, metrics
from v7.match import load, save


def unpack(trace, case, cfg, study, policy):
    r, p = cfg['runner'], cfg['protocol']
    dt = r['policy_dt']
    p.update(command_s=case['duration'], exclude_s=case['exclude'])
    axis = p['axes'].index(case['axis'])
    n = steps(p['command_s'], dt)
    total = n + steps(p['stop_s'], dt) + 1
    names = [leg + '_' + j for leg in r['legs'] for j in r['limb'] + [r['wheel']]]
    shapes = dict(command=(len(p['axes']),), signals=(len(study['signals']), len(names)),
                  motion=(len(cfg['study']['labels']),), pose=(5,), torque_sq=(len(names),))
    with np.load(trace, allow_pickle=False) as data:
        if data['sha'].item() != digest(policy):
            raise ValueError(f'Wrong weights in {trace}')
        rows = [data[k] for k in shapes]
        for array, shape in zip(rows, shapes.values()):
            if array.shape != (total,) + shape:
                raise ValueError(f'Missing data in {trace}')
    expected = np.zeros_like(rows[0])
    expected[:n, axis] = p['target']
    if not np.array_equal(rows[0], expected) or (rows[-1] < 0).any():
        raise ValueError(f'Incorrect commands or forces in {trace}')
    result = metrics(rows, cfg)
    del result['action_change']
    result['speed'] = result[cfg['study']['labels'][axis]]
    result['net'] = result[study['tracking'][axis]]
    result['peak_heading_deg'] = float(np.rad2deg(result['max_abs_yaw']))
    result['direction'] = int(result['speed'] > 0 and result['net'] > 0)
    split = steps(p['exclude_s'], dt)
    windows = dict(command=slice(0,n), start=slice(0,split), steady=slice(split,n),
                   stop=slice(n,total-1))
    rms = {k:dict(zip(names, np.sqrt(rows[-1][t].mean(0)))) for k,t in windows.items()}
    return result, rms


def short_replays(study, folder, cfg):
    ref = load(Path(study['model']) / study['nominal_reference'])
    arm = load(folder / 'nominal.csv')
    axes = [r['axis'] for r in ref]
    if not set(cfg['protocol']['axes']).issubset(axes) or len(axes) != len(set(axes)):
        raise ValueError('Missing or repeated nominal cases')
    for a, b in zip(ref, arm, strict=True):
        if a['sha'] != digest(paths(study)['candidate']) or any(
                a[k] != b[k] for k in ('sha', 'axis', 'command', 'mu')):
            raise ValueError('Short replay conditions differ')
        row = dict(axis=a['axis'], failed=max(int(x['failed']) for x in (a, b)))
        for key in cfg['study']['labels']:
            for arch, r in [('x86', a), ('arm64', b)]:
                value = float(r['sdk_' + key])
                if not np.isfinite(value):
                    raise ValueError('Bad replay')
                row[arch + '_' + key] = value
            row['abs_delta_' + key] = abs(row['arm64_' + key] - row['x86_' + key])
        yield row


def check(study, root, out):
    cfg = read(Path(study['config']))
    risk = read(Path(study['risk']))
    limits = read(Path(risk['limits']))['verification']
    lo, hi = limits['ratio']
    tolerance = read(Path(study['adapter']))['comparison']['speed_tolerance']
    target = cfg['protocol']['target']
    folder = root / 'traces'
    design = list(cases(study))
    if load(folder/'design.csv') != [{k: str(v) for k, v in c.items()} for c in design]:
        raise ValueError('Test conditions changed')
    all_rows, forces, comparison, expected = [], [], [], set()
    for c in design:
        meta = {k: c[k] for k in ('series', 'id', 'axis')}
        result, torque = {}, {}
        for role, policy in paths(study).items():
            for arch in ['x86', 'arm64']:
                trace = folder / f"{c['series']}-{c['id']}-{role}-{arch}.npz"
                expected.add(trace)
                score, rms = unpack(trace, c, cfg, study, policy)
                faults = []
                if score['failed']:
                    faults.append('posture')
                if not score['direction']:
                    faults.append('direction')
                if not lo <= score['speed']/target <= hi:
                    faults.append('speed')
                if c['axis'] != risk['paired']['yaw_axis'] and score['peak_heading_deg'] > limits['max_yaw_deg']:
                    faults.append('heading')
                row = dict(**meta, role=role, platform=arch, **score, passed=int(not faults),
                           flags=','.join(faults), trace_sha256=digest(trace))
                result[role, arch], torque[role, arch] = row, rms
                all_rows.append(row)
            x, a = (result[role, k] for k in ('x86', 'arm64'))
            delta = abs(a['speed'] - x['speed'])
            comparison.append(dict(**meta, role=role, x86=x['speed'], arm64=a['speed'],
                                   abs_delta=delta, within_tolerance=int(delta <= tolerance),
                                   same_outcome=int(x['flags'] == a['flags']),
                                   x86_flags=x['flags'], arm64_flags=a['flags']))
        for arch in ['x86', 'arm64']:
            cand, base = torque['candidate', arch], torque['factory', arch]
            for joint, value in cand['command'].items():
                ref = base['command'][joint]
                phases = {k+'_difference':cand[k][joint]-base[k][joint]
                          for k in cand if k!='command'}
                forces.append(dict(**meta, platform=arch, joint=joint,
                                   candidate_rms=value, factory_rms=ref,
                                   difference=value-ref, higher=int(value > ref), **phases))
    if set(folder.glob('*.npz')) != expected or len(expected) != len(all_rows):
        raise ValueError('Unexpected or duplicate logs')
    short = list(short_replays(study, root, cfg))
    summary = dict(weights={k: digest(v) for k,v in paths(study).items()},
                   traces=len(expected), tolerance=tolerance, real_robot=False,
                   short_delta={k:max(r['abs_delta_'+k] for r in short) for k in cfg['study']['labels']})
    for arch in ['arm64', 'x86']:
        rows = [r for r in all_rows if r['role'] == 'candidate' and r['platform'] == arch]
        joints = [r for r in forces if r['platform'] == arch]
        summary[arch] = dict(direction=sum(r['direction'] for r in rows), cases=len(rows),
                             passed=sum(r['passed'] for r in rows), posture_events=sum(r['failed'] for r in rows),
                             nominal_higher=sum(r['higher'] for r in joints if r['series']=='nominal'),
                             higher=sum(r['higher'] for r in joints), joint_pairs=len(joints))
    thresholds = []
    for arch in ('arm64','x86'):
        for series in ['nominal',*study['additional_start']]:
            joints = [r for r in forces if r['platform']==arch and r['series']==series]
            higher = [r for r in joints if r['higher']]
            thresholds.append(dict(platform=arch,series=series,comparisons=len(joints),
                                   higher=len(higher),worst=max(r['difference'] for r in joints)))
    delayed = []
    for row in all_rows:
        if row['role'] != 'candidate':
            continue
        case = next(c for c in design if c['series']==row['series'] and c['id']==row['id'])
        name = case['series'].partition('-lag')[0]
        if name not in study['delay_studies']:
            continue
        delayed.append(dict(series=name,id=row['id'],platform=row['platform'],axis=row['axis'],
                            delay_ms=case['delay'] * cfg['runner']['policy_dt'] * 1000,
                            speed=row['speed'],net=row['net'],passed=row['passed']))
    out.mkdir(parents=True)
    save(out/'heights.csv',thresholds)
    save(out/'latency.csv',delayed)
    for filename, data in [('results', all_rows), ('joints', forces), ('platforms', comparison), ('short', short)]:
        save(out/(filename+'.csv'), data)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('study', 'root', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    check(read(args.study), args.root, args.out)
