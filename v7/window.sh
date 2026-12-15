#!/usr/bin/env bash
set -eu
python -m v7.window --rules v7/compare.toml --config experiment.toml --root assets    --policy "${1:?policy}" --prior v6/policy.onnx --factory v6/results/factory    --prior-traces v6/results/nominal --nominal "${2:?measured traces}" --out "${3:?output}"
