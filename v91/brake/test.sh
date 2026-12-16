#!/usr/bin/env bash
set -euo pipefail
python -m v91.brake.test --config experiment.toml --root assets --bench v6/bench.toml --lib trial/v6/physics.so \
 --study v91/study.toml --reference v9/policy.onnx --parent v91/policy.onnx --model "${MODEL:-v91/brake/policy.onnx}" \
 --phase v91/brake/phase.toml --params v91/params.json --workers "${1:?workers}" --mode "${2:?mode}" --out "${3:?fresh CSV}" "${@:4}"
