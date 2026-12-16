#!/usr/bin/env bash
set -eu
export MUJOCO_GL=${MUJOCO_GL:-egl}
export LP_NUM_THREADS=${LP_NUM_THREADS:-1}
study=${1:?policy profile}
sdk=${2:?SDK package root}
frames=${3:?fresh frame folder}
out=${4:?output video}
jobs=${5:?workers}
python -m v8.movie --config experiment.toml --view v8/render.toml --scene accept/movie.toml \
 --policy "$study/policy.onnx" --sdk "$sdk" --results "$study/results" \
 --out "$frames" --video "$out" --workers "$jobs"
