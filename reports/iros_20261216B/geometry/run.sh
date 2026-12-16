#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/iros-envelope-20261216
umask 077
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=.
export TMPDIR=$PWD/tmp
mkdir -p "$TMPDIR"
exec taskset -c 103 nice -n 19 ionice -c 3 /root/autodl-tmp/.mm04-py312/bin/python -Bu sweep.py
