"""Recompute SDK results from recorded trajectories, optionally rerun the candidate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from emulation.cross import cases, compute, paths
from emulation.report import unpack
from gait import read
from sim import digest
from v7.match import load

ROOT = Path(__file__).resolve().parent


def review(args):
    plan = read(ROOT / 'test.toml')
    study = read(Path(plan['study']))
    # Freeze the original 22 scenarios even when a previous failure has been resolved.
    design = list(cases(study))
    factory = Path(plan['factory_traces'])
    if load(factory / 'design.csv') != [{k: str(v) for k, v in row.items()} for row in design]:
        raise ValueError('SDK design changed')
    study['model'] = str(ROOT)
    policies = paths(study)
    cfg = read(Path(study['config']))
    risk = read(Path(study['risk']))
    limits = read(Path(risk['limits']))['verification']
    report = json.loads((ROOT / 'review/review.json').read_text())
    sha = digest(policies['candidate'])
    if report['physical'] or report['sha'] != sha:
        raise ValueError('Unexpected review identity')
    recorded = load(ROOT / 'deployment.csv')
    actual = {(r['platform'], r['series'], r['id']): r for r in recorded}
    runners = {'x86': args.native, 'arm64': Path(study['guest'])}
    if len(actual) != len(recorded) or len(actual) != len(design) * len(runners):
        raise ValueError('Incomplete deployment table')
    if args.out:
        if not args.sdk or not args.native:
            raise ValueError('Specify --sdk and --native to regenerate trajectories')
        for key, expected in [('lib', 'arm_ort_sha256'), ('native_lib', 'x86_ort_sha256')]:
            if digest(args.sdk / study[key]) != study[expected]:
                raise ValueError('Unexpected runtime')
        args.out.mkdir()
        tasks = [(args, study, case, 'candidate', policies['candidate'], arch, runner)
                 for case in design for arch, runner in runners.items()]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(compute, tasks))
    for platform in runners:
        n_pass = n_above = total = 0
        starts = {k: [] for k in report['sdk'][platform]['starts']}
        for case in design:
            key = (platform, case['series'], case['id'])
            row = actual[key]
            if row['sha'] != sha or any(row[k] != str(v) for k, v in case.items()):
                raise ValueError(key)
            def measure(role, folder):
                label = '-'.join([case['series'], case['id'], role, platform]) + '.npz'
                return unpack(folder / label, case, cfg, study, policies[role])
            result, rms = measure('candidate', args.out or ROOT / 'traces')
            _, stock = measure('factory', factory)
            ratios = {j: v / stock['command'][j] for j, v in rms['command'].items()}
            above = sum(v > 1 for v in ratios.values())
            low, high = limits['ratio']
            ok = not result['failed'] and result['direction']
            ok = ok and low <= result['speed'] / cfg['protocol']['target'] <= high
            if case['axis'] != risk['paired']['yaw_axis']:
                ok = ok and result['peak_heading_deg'] <= limits['max_yaw_deg']
            for name, value in dict(result, **ratios, passed=int(ok), higher=above).items():
                np.testing.assert_allclose(value, float(row[name]), err_msg=str((key, name)))
            n_pass += int(ok)
            n_above += above
            total += len(ratios)
            if case['series'] in starts:
                starts[case['series']].extend(rms['start'][k] > stock['start'][k] for k in ratios)
        counts = dict(n=len(design), passed=n_pass, higher=n_above, pairs=total)
        if any(report['sdk'][platform][k] != v for k, v in counts.items()):
            raise ValueError('Summary differs')
        flags = sum(starts.values(), [])
        print(platform, counts, 'above factory in first window', sum(flags), '/', len(flags))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ('sdk', 'native', 'out'):
        cli.add_argument('--' + key, type=Path)
    cli.add_argument('--workers', type=int)
    review(cli.parse_args())
