#!/usr/bin/env bash
set -eu
python -m v9.trace --config experiment.toml --bench v6/bench.toml --gait v8/base.toml --params v8/params.json --root assets --protocol v9/routes.toml --lib trial/v6/physics.so --cases "$1" --model "$2" --workers "$3" --out "$4"
