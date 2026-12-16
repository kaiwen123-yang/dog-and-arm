#!/bin/bash
set -eu
umask 077
cd /root/autodl-tmp/iros-factor-20261216
exec 8>.reports.lock
flock -n 8 || exit 0
last=-1
while [[ ! -f delivery/closed.json ]]; do
  n=$(find delivery -maxdepth 1 -type f \( -name '*.verified.json' -o -name '*.done.json' -o -name '*.pairs.json' \) | wc -l)
  if [[ "$last" != "$n" ]]; then
    date -Is
    bash run.sh load_audit
    bash run.sh summary16
    bash run.sh dashboard
    last=$n
  fi
  if [[ -s delivery/load.done.json && -s delivery/transfer.done.json && -s delivery/mid.done.json && -s delivery/hand.done.json ]]; then
    bash run.sh load_audit --require-complete
    bash run.sh summary16
    bash run.sh dashboard
    bash run.sh summary16 --close
    break
  fi
  sleep 15
done
