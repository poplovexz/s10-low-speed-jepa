#!/usr/bin/env bash
set -eu
python -m v7.calibrate --config experiment.toml --root assets --gait v5/policy.toml --lib trial/v6/physics.so --study v7/search/cal.toml --conditions v7/conditions.toml --old policy.onnx "$@"
