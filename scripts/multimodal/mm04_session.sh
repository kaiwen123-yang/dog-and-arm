#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=/root/autodl-tmp/mm04-20261201
py=/root/autodl-tmp/.mm04-py312/bin/python
session=dog-arm-mm04
mkdir -p "$root/F/logs" "$root/inputs"
if ! tmux has-session -t "=$session" 2>/dev/null; then
    printf -v cmd 'cd %q && exec %q -u -m scripts.multimodal.mm04_dispatch --root %q >> %q 2>&1' "$PWD" "$py" "$root" "$root/F/logs/coordinator.log"
    tmux new-session -d -s "$session" -n scheduler "$cmd"
fi
tmux list-panes -t "=$session" -F '#{session_name} #{pane_pid} #{pane_dead}'

