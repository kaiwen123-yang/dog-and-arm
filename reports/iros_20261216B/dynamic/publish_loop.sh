#!/bin/bash
set -eu
cd /root/autodl-tmp/iros-dynamic-20261216
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' TZ=Asia/Shanghai
exec 9>.publisher.lock
flock -n 9 || exit 0
while true; do
  date -Is
  if ionice -c 3 nice -n 15 /root/autodl-tmp/.mm04-py312/bin/python -B publish_remote.py; then
    if [[ -f delivery/closed.json ]]; then
      /root/miniconda3/bin/python -B -c 'import json,glob; s=json.load(open(".publish/state.json")); assert not s["pending"] and s["count"]==len(glob.glob("receipts/*.json"))' && break
    fi
    sleep 26
  else
    sleep 25
  fi
done
