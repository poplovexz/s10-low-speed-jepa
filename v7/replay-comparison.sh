#!/usr/bin/env bash
# Use local, checksum-verified comparison inputs. Does not download or publish models.
set -euo pipefail
dest=${1:?fresh work folder}
jobs=${2:?worker count}
peer=${3:?path to 375-V2 ONNX}
history=${4:?path to 348-v179 ONNX beside the matching reference adapter}
data=${5:?folder containing public terrain samples}
mkdir -p "$dest" trial/v6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
test ! -e trial/v6/physics.so || test -s trial/v6/physics.so
if ! test -e trial/v6/physics.so; then bash v6/build.sh trial/v6/physics.so; fi
candidate=v7/policy.onnx
prior=v6/policy.onnx
rules=v7/compare.toml
spec=v7/conditions.toml
factory=assets/policy/policy.onnx
python - "$spec" "$peer" "$history" <<'PY'
import sys
from pathlib import Path
from sim import digest
from gait import read
settings=read(Path(sys.argv[1]))
for model,group in zip(sys.argv[2:],('peer','history'),strict=True):
    if digest(Path(model))!=settings[group]['sha']:
        raise SystemExit('Comparison model checksum mismatch')
PY
bash v7/make.sh v7/params.json v7/control.toml "$dest/rebuild.onnx"
cmp "$candidate" "$dest/rebuild.onnx"
ref=(--workers "$jobs" --policies "$candidate" "$peer" "$history")
bash v7/reference.sh "${ref[@]}" "$prior" --study v6/bench.toml \
  --sections flat transition payload near holdout brake_holdout --out "$dest/bench.csv"
bash v7/reference.sh "${ref[@]}" --study v7/fresh.toml --sections holdout --out "$dest/fresh.csv"
bash v7/reference.sh "${ref[@]}" "$prior" "$factory" --study v6/terrain.toml --out "$dest/terrain.csv"
bash v7/atlas.sh "${ref[@]}" "$factory" --data "$data" --out "$dest/atlas.csv"
bash v7/scenario.sh "${ref[@]}" "$prior" --out "$dest/axes.csv"
bash v7/scenario.sh "${ref[@]}" "$prior" --check --modes load unit_gravity --out "$dest/noise.csv"
bash v7/scenario.sh "${ref[@]}" --fresh --out "$dest/blind.csv"
python -m v7.match --rules "$rules" --model "$candidate" --prior "$prior" --config experiment.toml \
  --spec "$spec" --public v7/public394.csv --out "$dest/comparison" --axes "$dest/axes.csv" \
  --noise "$dest/noise.csv" --bench "$dest/bench.csv" --terrain "$dest/terrain.csv" \
  --atlas "$dest/atlas.csv" --blind "$dest/blind.csv" --fresh "$dest/fresh.csv"
