#!/usr/bin/env bash
# Run from this bundle with a fresh output directory.
set -euo pipefail
out=${1:?provide a fresh output directory}
workers=${2:?provide worker count}
py=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
mkdir "$out"
common=(--root assets --config experiment.toml)
"$py" gait.py "${common[@]}" --gait policy.toml --out "$out/policy.onnx"
cmp policy.onnx "$out/policy.onnx"
"$py" sim.py "${common[@]}" --out "$out/factory" --small
"$py" sim.py "${common[@]}" --policy "$out/policy.onnx" --out "$out/nominal" --small
"$py" parity.py "${common[@]}" --policy "$out/policy.onnx" --study audit.toml \
  --gait policy.toml --data "$out/nominal" --out "$out/parity.json"
for kind in sweep stress steps; do
  "$py" verify.py "${common[@]}" --study audit.toml --policy "$out/policy.onnx" \
    --workers "$workers" --kind "$kind" --out "$out/$kind.csv"
done
for kind in sequence return endurance; do
  "$py" sequence.py "${common[@]}" --sequence "$kind.toml" --policy "$out/policy.onnx" \
    --workers "$workers" --out "$out/$kind.csv"
done
"$py" check.py --results "$out" --policy "$out/policy.onnx" --config experiment.toml --study audit.toml
"$py" gait.py "${common[@]}" --gait v1.toml --out "$out/v1.onnx"
cmp v1.onnx "$out/v1.onnx"
for model in v1 policy; do
  "$py" diagnose.py "${common[@]}" --study unseen.toml --policy "$out/$model.onnx" \
    --workers "$workers" --out "$out/holdout-$model.csv"
done
"$py" compare.py --old "$out/holdout-v1.csv" --new "$out/holdout-policy.csv" \
  --study unseen.toml --out "$out/holdout-summary.csv"
