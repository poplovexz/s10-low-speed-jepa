#!/usr/bin/env bash
# Verify the local archive without a network, GPU, SDK runner or hardware.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
root=${1:?experiment root}
candidate=${2:?selected model directory}
baseline=${3:?fixed design model}
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
sha256sum --quiet -c accept/SHA256SUMS
sha256sum --quiet -c "$root/CHECKSUMS"
bash accept/build.sh "$(dirname "$baseline")" "$temp/source.onnx"
cmp "$temp/source.onnx" "$baseline"
python -m calibrate.report --study "$root/report.toml" --out "$temp/recomputed"
for variant in "$candidate" "$root/aligned"; do
  name=$(basename "$variant")
  python -m calibrate.extension --folder "$variant" --base "$baseline" --plan accept/audit.toml --out "$temp/recomputed/$name"
done
diff -qr "$temp/recomputed" "$root/verified"
python -m accept.evidence --folder "$candidate" --config experiment.toml --records "$candidate/hardware" --out "$temp/physical"
diff -qr "$temp/physical" "$candidate/unmeasured"
bash -n "$root/replay.sh"
for clip in "$candidate"/results/*.mp4; do
 ffmpeg -v error -xerror -threads 2 -i "$clip" -f null -
done
sha256sum "$candidate/policy.onnx"
