#!/usr/bin/env bash
# Use the AutoDL academic network first. An HTTP outage need not block a readback of this repository.
set -eu
source /etc/network_turbo >/dev/null
if [[ $# -eq 3 && $1 == fetch && $2 == origin && $3 == main ]]; then
    if git "$@"; then exit 0; fi
    endpoint=$(git remote get-url --push origin)
    case "$endpoint" in
        ssh://git@ssh.github.com:443/kaiwen123-yang/dog-and-arm.git|git@github.com:kaiwen123-yang/dog-and-arm.git)
            exec git fetch --no-tags "$endpoint" 'refs/heads/main:refs/remotes/origin/main' ;;
        *) exit 1 ;;
    esac
fi
exec git "$@"
