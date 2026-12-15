#!/usr/bin/env bash
set -eu
base=$(python -c 'import mujoco, pathlib; print(pathlib.Path(mujoco.__file__).parent)')
lib=$(find "$base" -name 'libmujoco.so.*' | head -1)
"${CXX:-g++}" -O3 -fPIC -shared -std=c++17 "$(dirname "$0")"/physics.cpp -I"$base/include" "$lib" -Wl,-rpath,"$base" -o "${1:?provide shared library output path}"
