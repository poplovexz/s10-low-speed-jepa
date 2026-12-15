#!/usr/bin/env bash
set -eu
python -m v6.bench --config experiment.toml --study v6/bench.toml --root assets --lib trial/v6/physics.so "$@"
