#!/usr/bin/env bash
set -eu
python -m v7.reference --root assets --config experiment.toml --lib trial/v6/physics.so --audit v6/audit.toml --spec v7/conditions.toml "$@"
