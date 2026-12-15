#!/usr/bin/env bash
set -eu
python -m v7.scenario --root assets --spec v7/conditions.toml --config experiment.toml "$@"
