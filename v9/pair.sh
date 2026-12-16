#!/usr/bin/env bash
set -euo pipefail
python -m v9.pair --config experiment.toml --spec v7/conditions.toml --root assets --lib trial/v6/physics.so \
  --study v6/bench.toml --speed v9/sweep.toml --source v8/results/bench.csv --reference v8/policy.onnx \
  --design v9/probe.toml --model "${1:?model}" --workers "${2:?workers}" --out "${3:?fresh directory}"
