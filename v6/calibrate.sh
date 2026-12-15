#!/usr/bin/env bash
set -eu
python -m v6.calibrate --config experiment.toml --root assets --gait v5/policy.toml --lib trial/v6/physics.so --study v6/search/cal.toml --old policy.onnx --params v6/search/seed-cal.json "$@"
