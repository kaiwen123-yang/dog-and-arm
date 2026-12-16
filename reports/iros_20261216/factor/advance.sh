#!/bin/bash
set -eu
cd /root/autodl-tmp/iros-factor-20261216
umask 077
exec 8>.advance.lock
flock -n 8 || exit 0
until [[ -s delivery/factor.done.json ]]; do sleep 5; done
while [[ -e HOLD ]]; do sleep 10; done
bash run.sh analyze --require-complete >logs/analyze.log 2>&1
bash run.sh load_dev >>logs/load_dev.log 2>&1
