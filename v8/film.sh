#!/usr/bin/env bash
set -eu
export MUJOCO_GL=${MUJOCO_GL:-egl}
export LP_NUM_THREADS=${LP_NUM_THREADS:-2}
dir=$(dirname "$0")
python -m v8.movie --config experiment.toml --view "$dir/render.toml" --scene "$dir/movie.toml" \
 --policy "$dir/policy.onnx" --sdk "${1:?SDK package}" --results "${2:?results directory}" \
 --out "${3:?fresh temporary folder}" --video "${4:?destination MP4}" --workers "${5:?workers}"
