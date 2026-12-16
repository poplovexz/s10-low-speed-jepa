#!/usr/bin/env bash
set -euo pipefail
python -m v9.build --config experiment.toml --root assets --base v8 --spec "${3:-v9/control.toml}" --variant "${2:-AB}" --out "${1:?new output file}"
