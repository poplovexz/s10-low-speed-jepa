#!/usr/bin/env bash
# Run from repo root. The configuration points at its own observer fit.
set -euo pipefail
gait=${1:?supply the gait TOML}
out=${2:?supply a new output directory}
workers=${3:?supply worker count}
py=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
mkdir "$out"
common=(--root assets --config experiment.toml)
"$py" gait.py "${common[@]}" --gait "$gait" --out "$out/policy.onnx"
"$py" sim.py "${common[@]}" --policy "$out/policy.onnx" --out "$out/nominal" --small
"$py" parity.py "${common[@]}" --policy "$out/policy.onnx" --study audit.toml \
    --gait "$gait" --data "$out/nominal" --out "$out/parity.json"
for kind in stress sweep steps; do
    "$py" verify.py "${common[@]}" --study audit.toml --policy "$out/policy.onnx" \
        --workers "$workers" --kind "$kind" --out "$out/$kind.csv"
done
for kind in return sequence endurance; do
    "$py" sequence.py "${common[@]}" --sequence "$kind.toml" --policy "$out/policy.onnx" \
        --workers "$workers" --out "$out/$kind.csv"
done
"$py" check.py --results "$out" --config experiment.toml --study audit.toml \
    --policy "$out/policy.onnx" | tee "$out/report.txt"
