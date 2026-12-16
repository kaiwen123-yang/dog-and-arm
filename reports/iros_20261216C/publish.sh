#!/bin/bash
set -eu
umask 077
cd /root/autodl-tmp/iros-progress-20261216
export TZ=Asia/Shanghai OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
exec 9>.publisher.lock
flock -n 9 || exit 0
py=/root/autodl-tmp/.mm04-py312/bin/python
until test -s acknowledged.json;do
  date -Is
  if nice -n 16 ionice -c 3 "$py" -B publish_remote.py; then
    if test -s delivery/final.json && test -s src/seal.py;then
        if bash run.sh seal;then
            if test -s acknowledged.json;then break;fi
            continue
        fi
    fi
    sleep 38
  else
    sleep 30
  fi
done
