#!/bin/bash
set -eu
umask 077
cd /root/autodl-tmp/iros-dynamic-20261216
exec 8>.report-loop
flock -n 8 || exit 0
until test -e extra/summary_done.json; do
  bash run.sh rollup && break
  date -Is
  sleep 45
done
