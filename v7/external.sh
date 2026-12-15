#!/usr/bin/env bash
set -eu
python -m v7.external --config experiment.toml --spec v7/conditions.toml --rules v7/compare.toml \
  --peer v7/peer.toml --policy v7/policy.onnx --out "${1:?test folder}" --workers "${2:?workers}" \
  --sdk "${3:?stock SDK checkout}" --project "${4:?375 repo root}" --cross "${5:?394 repo root}"
