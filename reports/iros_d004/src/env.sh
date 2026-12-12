#!/bin/bash
set -e
source /root/autodl-tmp/iros-stages-20261212-01a26974/src/stage_env.sh
export R=/root/autodl-tmp/iros-d004-20261212
export PYTHONPATH="$R/src:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
export DECID=IROS-D004 DECSHA=6da7e265a2912cee4f7bd0b5d02ddb8d3faf6a106679afc7601a42ed17f68c3f
test "$(sha256sum "$R/src/decision.json" | cut -d' ' -f1)" = "$DECSHA"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TZ=Asia/Shanghai
