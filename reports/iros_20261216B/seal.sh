#!/bin/bash
set -eu
cd /root/autodl-tmp/iros-dynamic-20261216
umask 077
exec 5>.seal.lock
flock -n 5 || exit 0
until [[ -s delivery/closed.json ]];do sleep 20;done
exec 4>.publisher.lock
flock 4
export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' TZ=Asia/Shanghai
while true;do
  date -Is
  if nice -n 15 /root/autodl-tmp/.mm04-py312/bin/python -B publish_remote.py &&
     bash run.sh check_publication --final > tmp/terminal.partial; then
    mv -f tmp/terminal.partial terminal.json
    break
  fi
  sleep 60
done
