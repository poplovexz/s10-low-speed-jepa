#!/usr/bin/env bash
# Run in the repository root. The destination must be new.
set -euo pipefail
variant=${1:?profile folder}
out=${2:?new output ONNX}
args=()
case "$variant" in
 accept) study=accept/spec.toml; yaw=accept/turn.json ;;
 accept/stable) study=accept/stance/spec.toml; yaw=accept/stance/turn.json ;;
 accept/low) study=accept/spec.toml; yaw=accept/turn.json; args=(--branch Y accept/low/side.json) ;;
 accept/stance|accept/guard) study="$variant/spec.toml"; yaw=accept/stance/turn.json; args=(--branch Y accept/low/side.json) ;;
 *) study="$variant/spec.toml"; yaw=accept/stance/turn.json; args=(--branch Y "$variant/side.json") ;;
esac
python -m accept.build --study "$study" --branch Yaw "$yaw" "${args[@]}" --out "$out"
cmp "$variant/policy.onnx" "$out"
