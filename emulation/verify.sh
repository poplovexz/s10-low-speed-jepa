#!/usr/bin/env bash
set -euo pipefail
dir=${1:?path to emulation directory}
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
sha256sum --quiet -c "$dir/SHA256SUMS"
python -m emulation.report --study "$dir/study.toml" --root "$dir/records" --out "$scratch/proof"
diff -qr "$scratch/proof" "$dir/verified"
python -m emulation.selection --folder "$dir" --out "$scratch/variants"
diff -qr "$scratch/variants" "$dir/selection"
for f in "$dir"/*.sh; do bash -n "$f"; done
cat "$scratch/proof/summary.json"
