#!/usr/bin/env bash
# Run in the project root from the environment containing MuJoCo and ONNX Runtime.
set -euo pipefail
out=${1:?fresh output folder}
workers=${2:?worker count}
mkdir -p trial/v6 "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash v6/build.sh trial/v6/physics.so
bash v6/make.sh v6/params.json "$out/rebuilt.onnx"
cmp "$out/rebuilt.onnx" v6/policy.onnx
base=(--root assets --config experiment.toml)
python sim.py "${base[@]}" --small --policy v6/policy.onnx --out "$out/nominal"
python parity.py "${base[@]}" --study v6/audit.toml --gait v5/policy.toml --policy v6/policy.onnx \
  --data "$out/nominal" --out "$out/parity.json"
python contact_audit.py "${base[@]}" --study v6/audit.toml --old policy.onnx --new v6/policy.onnx \
  --out "$out/contact.csv" --workers "$workers"
bash v6/bench.sh --workers "$workers" --sections flat transition payload near holdout brake_holdout \
  --policies policy.onnx v6/policy.onnx --out "$out/paired.csv"
bash v6/terrain.sh --workers "$workers" --policies assets/policy/policy.onnx policy.onnx v6/policy.onnx \
  --out "$out/terrain.csv"
for kind in return endurance; do
  python sequence.py "${base[@]}" --policy v6/policy.onnx --sequence "$kind.toml" \
    --out "$out/$kind.csv" --workers "$workers"
done
python sim.py "${base[@]}" --small --out "$out/factory"
python -m v6.assess --folder "$out" --old policy.onnx --new v6/policy.onnx --prior v5/results/nominal
bash v6/retest.sh "$out" "$workers"
