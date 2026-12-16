#!/usr/bin/env bash
# Offline closed-loop rerun. Use only inspected dependencies in an isolated environment.
set -euo pipefail
folder=${1:?candidate folder}
work=${2:?new directory for replays}
jobs=${3:?number of workers}
maps=${4:?heightmap folder}
sdk=${5:?SDK root}
suite=${6:?reviewed test scripts}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD
mkdir "$work"
export MODEL=$work/policy.onnx
out=$work/results
mkdir "$out"
bash accept/build.sh "$folder" "$MODEL"
for stage in bench core terrain; do
 bash v91/validate.sh "$out" "$jobs" "$stage"
done
bash v91/brake/test.sh "$jobs" repeat "$out/repeat.csv"
bash v7/atlas.sh --data "$maps" --policies "$MODEL" --workers "$jobs" --out "$out/atlas.csv"
bash v9/challenge.sh --policies "$MODEL" --workers "$jobs" --frozen "$MODEL" --out "$out/challenge.csv"
for phase in check fresh; do
 bash v7/scenario.sh --workers "$jobs" --policies "$MODEL" "--$phase" --modes load --out "$out/load-$phase.csv"
done
python -m accept.transfer --model "$MODEL" --plan accept/transfer.toml --workers "$jobs" --out "$out/transfer.csv"
python -m accept.robust --model "$MODEL" --plan accept/robust.toml --workers "$jobs" --out "$out/robust"
python -m accept.robust --model "$MODEL" --plan accept/robust.toml --workers "$jobs" --design accept/field/policy.onnx --out "$out/paired"
python -m accept.heading --plan accept/robust.toml --model "$MODEL" --source "$out/robust/rows.csv" --workers "$jobs" --out "$out/heading"
bash v91/sdk.sh "$out" "$sdk"
python -m accept.suite --baseline v91/factory.json --folder "$suite" --sdk "$sdk" --model "$MODEL" \
 --schema v7/peer.toml --out "$work" --workers "$jobs"
python -m accept.measure --model "$MODEL" --copy "$folder/policy.onnx" --cfg experiment.toml \
 --stock v91/factory.json --schema v7/peer.toml --suite "$work/suite.json" \
 --joystick "$work/joystick.json" --folder "$out"
python -m accept.audit --folder "$work" --plan accept/audit.toml --out "$work/audit"
python -m accept.matrix --folder "$work" --plan accept/audit.toml --out "$work/audit"
