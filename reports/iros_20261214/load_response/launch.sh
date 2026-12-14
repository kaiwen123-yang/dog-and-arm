#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TZ=Asia/Shanghai PYTHONUTF8=1
export TMPDIR="$PWD/tmp"
unset PYTHONPATH MM04_CONTACT_ROOT
test ! -e complete.json
(cd shadow && sha256sum --quiet -c ../sources.sha256)
sha256sum --quiet -c spec.sha256
exec ionice -c 3 nice -n 19 chrt -i 0 /root/autodl-tmp/.mm04-py312/bin/python -uB src/dispatch.py

