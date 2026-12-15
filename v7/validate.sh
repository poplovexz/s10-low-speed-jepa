#!/usr/bin/env bash
# From project root in the pinned Python environment. Writes new outputs only.
set -euo pipefail
out=${1:?fresh output folder}
jobs=${2:?parallel jobs}
model=${3:?policy}
mkdir -p "$out"
base=(--config experiment.toml --root assets)
run=(--workers "$jobs" --policies "$model")
bash v7/scenario.sh "${run[@]}" --out "$out/axes.csv"
bash v7/scenario.sh "${run[@]}" --check --modes load unit_gravity --out "$out/noise.csv"
bash v6/bench.sh "${run[@]}" --sections flat transition payload near holdout brake_holdout --out "$out/bench.csv"
bash v6/terrain.sh "${run[@]}" --out "$out/terrain.csv"
python sim.py "${base[@]}" --small --policy "$model" --out "$out/nominal"
python contact_audit.py "${base[@]}" --study v7/audit.toml --old v6/policy.onnx --new "$model" \
  --out "$out/contact.csv" --workers "$jobs"
for test in return endurance; do
  python sequence.py "${base[@]}" --policy "$model" --sequence "$test.toml" \
    --out "$out/$test.csv" --workers "$jobs"
done
python sim.py "${base[@]}" --small --out "$out/factory"
python -m v7.checkpoint "${base[@]}" --audit v7/audit.toml --gait v5/policy.toml \
  --data "$out/nominal" --policy "$model" --out "$out/parity.json"
bash v7/window.sh "$model" "$out/nominal" "$out"
