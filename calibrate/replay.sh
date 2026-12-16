#!/usr/bin/env bash
# Offline only. Run in an isolated copy with the dependencies listed in the reproduction guide.
set -euo pipefail
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
folder=${1:?candidate folder}
where=${2:?fresh export or existing export for additional studies}
workers=${3:?number of workers}
source_model=${4:?model used for the fixed environment design}
shift 4
export MODEL="$where/policy.onnx"
out="$where/results"
for stage in "$@"; do
 case "$stage" in
  build)
    mkdir "$where"
    mkdir "$out"
    python -m calibrate.build --plan "$folder/study.toml" --out "$MODEL"
    cmp "$MODEL" "$folder/policy.onnx" ;;
  suite)
    python -m accept.suite --baseline v91/factory.json --folder "${SUITE:?reviewed test scripts}" \
     --sdk "${SDK:?SDK checkout}" --model "$MODEL" --schema v7/peer.toml --out "$where" --workers "$workers"
    python -m accept.measure --model "$MODEL" --copy "$folder/policy.onnx" --cfg experiment.toml \
     --stock v91/factory.json --schema v7/peer.toml --suite "$where/suite.json" \
     --joystick "$where/joystick.json" --folder "$out" ;;
  sdk) bash v91/sdk.sh "$out" "${SDK:?SDK checkout}" ;;
  paired)
    python -m accept.robust --plan accept/robust.toml --model "$MODEL" --design "$source_model" \
     --workers "$workers" --out "$out/paired" ;;
  robust)
    python -m accept.robust --plan accept/robust.toml --model "$MODEL" --workers "$workers" --out "$out/robust" ;;
  challenge)
    bash v9/challenge.sh --policies "$MODEL" --workers "$workers" --frozen "$source_model" --out "$out/challenge.csv" ;;
  blind)
    bash v9/challenge.sh --policies "$MODEL" "$source_model" --workers "$workers" --frozen "$MODEL" --out "$out/fresh-load.csv" ;;
  transfer)
    python -m accept.transfer --plan accept/transfer.toml --model "$MODEL" --workers "$workers" --out "$out/transfer.csv" ;;
  probes) bash v9/pair.sh "$MODEL" "$workers" "$out/probes" ;;
  bench|terrain) bash v91/validate.sh "$out" "$workers" "$stage" ;;
  repeat) bash v91/brake/test.sh "$workers" repeat "$out/repeat.csv" ;;
  atlas)
    bash v7/atlas.sh --data "${MAPS:?height map folder}" --policies "$MODEL" --workers "$workers" --out "$out/atlas.csv" ;;
  yaw)
    python -m calibrate.stream --plan calibrate/stream.toml --model "$MODEL" --base "$source_model" \
     --workers "$workers" --stage yaw --out "$out/yaw.csv" ;;
  audit)
    python -m accept.audit --folder "$where" --plan accept/audit.toml --out "$where/audit" ;;
  *) echo "Unexpected study $stage" >&2;exit 1 ;;
 esac
done
