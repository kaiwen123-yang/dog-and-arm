#!/bin/bash
set -eu
umask 077
cd /root/autodl-tmp/iros-mobile-20261215
export PATH=/root/autodl-tmp/.mm04-py312/bin:$PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=$PWD/src:$PWD/parent TMPDIR=$PWD/tmp MUJOCO_GL=disable LP_NUM_THREADS=1 TZ=Asia/Shanghai
case "$1" in reference|mobile|audit_mobile|revision|select_mobile|mobile2|verify_mobile) ;; *) exit 2;; esac
exec ionice -c 3 nice -n 19 chrt -i 0 python -uB "src/$1.py" "${@:2}"
