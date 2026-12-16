#!/usr/bin/env bash
set -euo pipefail
export MUJOCO_GL=${MUJOCO_GL:-egl}
export LP_NUM_THREADS=${LP_NUM_THREADS:-1}
folder=${1:?profile}
python -m accept.compare_movie --policy "$folder/policy.onnx" --results "$folder/results" \
  --config experiment.toml --view v8/render.toml --scene accept/movie.toml \
  --sdk "${2:?SDK package}" --frames "${3:?candidate frame folder}" --out "${4:?stock frame folder}" \
  --video "${5:?output file}" --workers "${6:?workers}" --mode "${7:-both}"
