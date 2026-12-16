#!/bin/bash
set -euo pipefail
umask 077
cd /root/autodl-tmp/iros-close-20261216
export PATH=/root/autodl-tmp/.mm04-py312/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' TMPDIR="$PWD/tmp" MUJOCO_GL=disable
file="$1"
shift
exec ionice -c 3 nice -n 19 chrt -i 0 python -uB "src/$file.py" "$@"
