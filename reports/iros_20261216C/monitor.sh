#!/bin/bash
set -eu
cd /root/autodl-tmp/iros-progress-20261216
umask 077
exec 8>.summary.lock
flock -n 8 || exit 0
until test -s delivery/final.json;do
    if bash run.sh report;then break;fi
    date -Is
    sleep 40
done
