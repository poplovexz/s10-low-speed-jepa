#!/usr/bin/env bash
set -euo pipefail
folder=${1:?model folder}
file=${2:?copy used in external replay}
base=${3:?replay directory}
name=$(basename "$file" .onnx)
python -m accept.measure --model "$folder/policy.onnx" --copy "$file" --suite "$base/$name.json" \
 --joystick "$base/$name-joy.json" --cfg experiment.toml --schema v7/peer.toml \
 --stock v91/factory.json --folder "$folder/results"
