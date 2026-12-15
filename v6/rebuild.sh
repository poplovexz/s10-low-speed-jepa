#!/usr/bin/env bash
# Recover the selected settings from the saved tuning checkpoint and rank table.
set -euo pipefail
dest=${1:?fresh folder}
mkdir -p "$dest"
gzip -dc v6/results/search/brake3.csv.gz > "$dest/brake3.csv"
python -m v6.select --study v6/search/select.toml --params v6/search/seed-brake3.json --out "$dest"
python -m v6.rank --data "$dest/brake3.csv" --rank v6/search/rank.toml \
  --study v6/search/brake3.toml --params "$dest/l.json" --out "$dest"
cmp "$dest/l-1.json" v6/params.json
bash v6/make.sh "$dest/l-1.json" "$dest/rebuilt.onnx"
cmp "$dest/rebuilt.onnx" v6/policy.onnx
