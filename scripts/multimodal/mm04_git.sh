#!/usr/bin/env bash
# The AutoDL proxy supports GitHub HTTPS. Writes use the repository deploy key.
set -eu
source /etc/network_turbo >/dev/null
exec git "$@"

