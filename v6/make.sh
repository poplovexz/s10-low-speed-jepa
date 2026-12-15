#!/usr/bin/env bash
set -eu
python -m v6.export --config experiment.toml --gait v5/policy.toml --mix v6/mix.toml --root assets --old policy.onnx --params "${1:?settings}" --out "${2:?path.onnx}"
