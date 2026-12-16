#!/usr/bin/env bash
# Pass a fresh output file. Run from the repository root.
set -euo pipefail
dest=${1:?output ONNX}
test ! -e "$dest"
dir=$(dirname "$0")
python -m v8.build --config experiment.toml --root assets --gait "$dir/base.toml" \
  --mix "$dir/mix.toml" --options "$dir/control.toml" --settings "$dir/settings.json" \
  --params "$dir/params.json" --cross "$dir/steering.json" --out "$dest"
