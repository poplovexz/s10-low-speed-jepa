#!/usr/bin/env bash
set -euo pipefail
python -m v91.build --config experiment.toml --root assets --base v8/base.toml --parent v9/policy.onnx \
  --study "${3:-v91/control.toml}" --params "${2:-v91/params.json}" --out "${1:?new output}"
