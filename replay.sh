#!/usr/bin/env bash
# Run from the repo root in an activated Python environment.
set -euo pipefail
out=${1:?supply a fresh directory}
workers=${2:?supply worker count}
py=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
common=(--root assets --config experiment.toml)
bash validate.sh v5/policy.toml "$out" "$workers"
cmp policy.onnx "$out/policy.onnx"
"$py" gait.py "${common[@]}" --gait v2.toml --out "$out/v2.onnx"
cmp v2.onnx "$out/v2.onnx"
"$py" sim.py "${common[@]}" --small --out "$out/factory"
for study in holdout extended; do
  for label in v2 v5; do
    model=$out/policy.onnx
    if [[ $label == v2 ]]; then model=$out/v2.onnx; fi
    "$py" diagnose.py "${common[@]}" --study "v5/$study.toml" --policy "$model" \
      --workers "$workers" --out "$out/$study-$label.csv"
  done
  "$py" compare.py --old "$out/$study-v2.csv" --new "$out/$study-v5.csv" \
    --versions V2 V5 --study "v5/$study.toml" --out "$out/$study-summary.csv"
done
"$py" contact_audit.py "${common[@]}" --study v5/holdout.toml --old "$out/v2.onnx" \
  --new "$out/policy.onnx" --workers "$workers" --out "$out/contact.csv"
cat "$out/holdout-summary.csv" "$out/extended-summary.csv"
"$py" diagnose.py "${common[@]}" --study v4/extended.toml --policy "$out/policy.onnx" \
  --workers "$workers" --out "$out/retest.csv"
"$py" compare.py --old v4/results/extended-v4.csv --new "$out/retest.csv" \
  --study v4/extended.toml --versions V4 V5 --out "$out/retest-summary.csv"
