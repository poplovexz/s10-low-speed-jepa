#!/usr/bin/env bash
set -eu
runner=${1:?native SDK runner}
sdk=${2:?new SDK test staging folder}
results=${3:?folder containing the nominal traces}
model=${4:?candidate}
mkdir -p "$sdk/policy"
ln -s "$PWD/assets/S10_description" "$sdk/S10_description"
cp "$model" "$sdk/policy/policy.onnx"
python sdk_test.py --config experiment.toml --spec sdk.toml --runner "$runner" --sdk "$sdk" \
    --reference "$results/nominal" --out "$results/sdk-nominal.csv"
