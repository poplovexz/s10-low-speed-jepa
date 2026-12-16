#!/usr/bin/env bash
set -euo pipefail
exec "${QEMU_ARM:?QEMU executable}" -cpu "${ARM_CPU:?emulated CPU}" -U LD_LIBRARY_PATH \
  -L "${ARM_SYSROOT:?AArch64 runtime}" "${ARM_RUNNER:?cross-built offline runner}" "$@"
