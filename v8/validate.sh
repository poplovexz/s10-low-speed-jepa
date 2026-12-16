#!/usr/bin/env bash
# Run in the repository root. All model, SDK and evaluation inputs are read-only.
set -euo pipefail
out=$(realpath -m "${1:?new results directory}")
jobs=${2:?workers}
checkout=$(realpath "${3:?SDK checkout}")
suite=$(realpath "${4:?evaluation scripts folder}")
bank=$(realpath "${5:?terrain data folder}")
here=$(dirname "$0")
model=$here/policy.onnx
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
test ! -e "$out"
mkdir -p "$out" trial/v6
bash v6/build.sh trial/v6/physics.so
bash "$here/make.sh" "$out/rebuilt.onnx"
cmp "$model" "$out/rebuilt.onnx"
base=(--config experiment.toml --root assets)
run=(--workers "$jobs" --policies "$model")
python sim.py "${base[@]}" --small --policy "$model" --out "$out/nominal"
python -m v7.checkpoint "${base[@]}" --audit v7/audit.toml --gait "$here/base.toml" \
  --data "$out/nominal" --policy "$model" --out "$out/parity.json"
python prepare_sdk.py --config experiment.toml --spec sdk.toml --checkout "$checkout" \
  --policy "$model" --reference "$out/parity.json" --out "$out/ws"
sdk="$out/ws/src/S10_sdk_deploy"
bash build_runner.sh "$sdk" x86 "$out/runner"
compare=(--config experiment.toml --spec sdk.toml --runner "$out/runner" --sdk "$sdk")
python sdk_test.py "${compare[@]}" --reference "$out/nominal" --out "$out/sdk-nominal.csv"
python -m v7.precision "${compare[@]}" --out "$out/sdk-precision.csv"
bash v7/scenario.sh "${run[@]}" --out "$out/axes.csv"
bash v7/scenario.sh "${run[@]}" --check --modes load --out "$out/noise.csv"
bash v7/scenario.sh "${run[@]}" --fresh --out "$out/blind.csv"
bash v6/bench.sh "${run[@]}" --sections flat transition payload near holdout brake_holdout --out "$out/bench.csv"
bash v6/terrain.sh "${run[@]}" --out "$out/terrain.csv"
bash v7/atlas.sh "${run[@]}" --data "$bank" --out "$out/atlas.csv"
python -m v7.locked --model "$model" --study v7/fresh.toml init --output "$out/random.toml"
for kind in fresh random; do
  source=v7/fresh.toml
  if [[ $kind == random ]]; then source=$out/random.toml; fi
  bash v7/reference.sh "${run[@]}" --study "$source" --sections holdout --out "$out/$kind.csv"
done
python -m v8.tests --folder "$suite" --sdk "$checkout" --model "$model" \
  --schema v7/peer.toml --out "$out" --workers "$jobs"
python -m v8.report --config experiment.toml --model "$model" --schema v7/peer.toml \
  --out "$out" --tables "$out"/{bench,fresh,random}.csv \
  --suite "$out/suite.json" --dynamic "$out/joystick.json"
bash "$here/sweep.sh" "$jobs" "$out/sweep.csv"
bash "$here/check.sh" "$out"
