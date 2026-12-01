#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=/root/autodl-tmp/mm04-20261201
py=/root/autodl-tmp/.mm04-py312/bin/python
session=dog-arm-mm04
mkdir -p "$root/F/logs" "$root/inputs"
printf -v cmd 'cd %q && exec %q -u -m scripts.multimodal.mm04_dispatch --root %q >> %q 2>&1' "$PWD" "$py" "$root" "$root/F/logs/coordinator.log"
if ! tmux has-session -t "=$session" 2>/dev/null; then
    tmux new-session -d -s "$session" -n scheduler "$cmd"
elif ! tmux list-windows -t "$session" -F '#{window_name}' | grep -Fxq scheduler; then
    tmux new-window -d -t "$session:" -n scheduler "$cmd"
fi
if ! tmux list-windows -t "$session" -F '#{window_name}' | grep -Fxq publication; then
    printf -v pub 'cd %q && exec %q -u -m scripts.multimodal.mm04_publish --watch --root %q >> %q 2>&1' "$PWD" "$py" "$root" "$root/F/logs/publication.log"
    tmux new-window -d -t "$session:" -n publication "$pub"
fi
tmux list-panes -t "=$session" -F '#{session_name} #{pane_pid} #{pane_dead}'

