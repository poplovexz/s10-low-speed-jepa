"""Validate every model boundary from the frozen checkpoint to the submitted ONNX."""
import hashlib
import json
from pathlib import Path

import onnx

from gait import read
from sim import digest
from .compiler import build, redistribute, restart


def check(model, expected):
    onnx.checker.check_model(model, full_check=True)
    binary = model.SerializeToString()
    if hashlib.sha256(binary).hexdigest() != expected:
        raise ValueError(f"Model differs from {expected}")
    return binary


def main():
    folder = Path(__file__).resolve().parent
    compiler = folder / 'compiler'
    record = json.loads((compiler / 'settings.json').read_text())
    profile = read(compiler / 'profile.toml')
    config = read(Path(read(Path(profile['study']))['config']))
    model, source = build.assemble(profile, read(compiler / 'feedback.toml'))
    if source != record['base']:
        raise ValueError('Invalid starting checkpoint')
    step = record['restart']
    restart.attach(model, config, step['plan'], step['option'], profile)
    check(model, record['parent'])
    motion = read(Path(profile['motion']))
    base = read(Path(motion['paths']['base']))
    rule = record['plan']
    if any(record['option'][k] != v for k, v in rule['defaults'].items()):
        raise ValueError('Expected the unmodified transition thresholds')
    redistribute.apply(model, rule, record['option'], config, base)
    binary = check(model, record['sha'])
    target = folder / 'policy.onnx'
    if binary != target.read_bytes():
        raise ValueError('Published policy differs from the assembled graph')
    print('Byte-identical ONNX', digest(target))


if __name__ == '__main__':
    main()
