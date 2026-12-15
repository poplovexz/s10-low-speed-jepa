#!/usr/bin/env bash
set -eu
python -m v7.build --config experiment.toml --gait v5/policy.toml --mix v6/mix.toml --root assets --old policy.onnx --params "${1:?settings}" --options "${2:?options}" --out "${3:?path.onnx}"
