#!/usr/bin/env bash
set -eu
export MUJOCO_GL=${MUJOCO_GL:-egl}
export LP_NUM_THREADS=${LP_NUM_THREADS:-2}
python -m v7.movie --config experiment.toml --view render.toml --scene v7/movie.toml --policy v7/policy.onnx --sdk "${5:?SDK directory with visual meshes}" --results "${1:?data folder}" --out "${2:?new working directory}" --video "${3:?destination MP4}" --workers "${4:?worker count}"
