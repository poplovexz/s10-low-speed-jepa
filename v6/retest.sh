#!/usr/bin/env bash
set -euo pipefail
out=${1:?results folder}
workers=${2:?worker count}
for spec in extended holdout; do
    python diagnose.py --root assets --config experiment.toml --study "v5/$spec.toml" \
        --policy v6/policy.onnx --workers "$workers" --out "$out/$spec-v6.csv"
    python compare.py --study "v5/$spec.toml" --old "v5/results/$spec-v5.csv" \
        --new "$out/$spec-v6.csv" --versions V5 V6 --out "$out/$spec-summary.csv"
done
