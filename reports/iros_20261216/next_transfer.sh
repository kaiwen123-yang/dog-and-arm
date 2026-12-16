#!/bin/bash
set -eu
cd /root/autodl-tmp/iros-factor-20261216
umask 077
exec 8>.transfer-start.lock
flock -n 8 || exit 0
until [[ -s delivery/hand.done.json && -s delivery/mid.done.json && ! -e HOLD ]]; do sleep 8; done
exec bash run.sh execute_transfer
