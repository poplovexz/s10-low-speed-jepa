#!/bin/bash
set -eu
python -m v9.challenge --root assets --config experiment.toml --bench v6/bench.toml --study v9/challenge.toml --lib trial/v6/physics.so "$@"
