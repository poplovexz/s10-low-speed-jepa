#!/usr/bin/env bash
set -eu
name=${1:?study}
out=${2:?results}
count=${3:?workers}
shift 3
python -m v6.search --config experiment.toml --gait v5/policy.toml --old policy.onnx --lib trial/v6/physics.so --study "v6/search/$name.toml" --root assets --out "trial/v6/$out.csv" --workers "$count" "$@"
