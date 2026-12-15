#!/usr/bin/env bash
set -euo pipefail
sdk=$(realpath "${1:?provide the S10_sdk_deploy package path}")
ort="$sdk/third_party/onnxruntime/${2:?provide the SDK platform}"
out=${3:?provide the executable output path}
test ! -e "$out"
"${CXX:-g++}" -std=c++17 -O2 -I"$sdk/include/types" -I"$sdk/include/utils" \
  -I"$sdk/third_party/eigen" -I"$sdk/run_policy" -I"$ort/include" sdk_runner.cpp \
  -L"$ort/lib" -Wl,-rpath,"$ort/lib" -lonnxruntime -pthread -o "$out"
