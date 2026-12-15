#!/usr/bin/env bash
set -eu
name=${1:?study}
initial=${2:?seed}
count=${3:?workers}
out=${4:-$name}
python -m v7.search --config experiment.toml --gait v5/policy.toml --old v6/policy.onnx --lib trial/v6/physics.so --study "v7/search/$name.toml" --root assets --out "trial/v7/$out.csv" --workers "$count" --initial "$initial"
