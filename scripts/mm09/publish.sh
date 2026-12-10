#!/usr/bin/env bash
set -eu
source /etc/network_turbo >/dev/null
export GIT_TERMINAL_PROMPT=0
exec python -u -m scripts.mm09.publish
