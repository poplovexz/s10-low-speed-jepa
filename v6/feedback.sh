#!/usr/bin/env bash
set -eu
dest=${1:?folder}
python -m v6.feedback --study v6/search/cal.toml --data "$dest/cal.npz" --bank v6/search/feedback.toml --params "$dest/cal.json" --dest "$dest"
for cfg in "$dest"/feedback-*.json; do bash v6/make.sh "$cfg" "${cfg%.json}.onnx"; done
