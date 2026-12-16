#!/usr/bin/env bash
# Rebuild both offline C++ adapters from the pinned vendor SDK and generate new traces.
set -euo pipefail
plan=${1:?path to emulation/study.toml}
target=${2:?new output folder}
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
: "${SDK:?local SDK git checkout}" "${ARM_SYSROOT:?AArch64 runtime root}" "${JOBS:?worker count}"
read_field() {
  python - "$@" <<'PY'
import sys, tomllib
with open(sys.argv[1], 'rb') as f:
    option = tomllib.load(f)
for field in sys.argv[2:]:
    option = option[field]
print(option)
PY
}
mkdir "$target"
config=$(read_field "$plan" config)
spec=$(read_field "$plan" adapter)
model=$(read_field "$plan" model)
package="$target/ws/$(read_field "$config" source package)"
export ARM_RUNNER="$target/runner-arm"
ARM_CPU=$(read_field "$plan" cpu)
QEMU_ARM=$(command -v "$(read_field "$plan" emulator)")
export ARM_CPU QEMU_ARM
guest=$(read_field "$plan" guest)
test -x "$guest"
test -d "$ARM_SYSROOT"
python prepare_sdk.py --config "$config" --spec "$spec" --checkout "$SDK" \
  --policy "$model/policy.onnx" --reference "$model/results/parity.json" --out "$target/ws"
bash build_runner.sh "$package" x86 "$target/runner-x86"
CXX="${ARM_CXX:-aarch64-linux-gnu-g++}" bash build_runner.sh "$package" arm "$ARM_RUNNER"
readelf -h "$ARM_RUNNER" | grep -F AArch64
python -m v7.precision --config "$config" --spec "$spec" --runner "$guest" \
  --sdk "$package" --out "$target/nominal.csv"
python -m emulation.cross --study "$plan" --sdk "$package" --native "$target/runner-x86" \
  --workers "$JOBS" --out "$target/traces"
python -m emulation.report --study "$plan" --root "$target" --out "$target/report"
cat "$target/report/summary.json"
