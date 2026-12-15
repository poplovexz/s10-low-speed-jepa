#!/usr/bin/env bash
set -eu
python -m v6.terrain --config experiment.toml --study v6/terrain.toml --root assets --lib trial/v6/physics.so --audit v6/audit.toml "$@"
