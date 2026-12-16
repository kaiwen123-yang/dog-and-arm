#!/bin/bash
set -eu
umask 077
cd /root/autodl-tmp/iros-dynamic-20261216
exec 6>.audit-supervisor
flock -n 6 || exit 0
until [[ -s delivery/closed.json ]]; do
  bash run.sh audit_cycle && break
  date -Is
  sleep 40
done
