#!/bin/bash
set -eu
umask 077
cd /root/autodl-tmp/iros-dynamic-20261216
exec 7>.advance.lock
flock -n 7 || exit 0
until [[ -s delivery/monitor.done.json && ! -e HOLD ]]; do sleep 4; done
exec bash run.sh program
