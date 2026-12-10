#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
R=/root/autodl-tmp/mm08-20261210
P=/root/autodl-tmp/.mm04-py312/bin/python
S=dog-arm-mm08-20261210
export PYTHONPATH="$PWD:$PWD/scripts" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
umask 077
mkdir -p "$R/logs" "$R/queue" "$R/ledger"
if [[ "${1:-}" == worker ]];then
  exec 8>"$R/supervisor.lock"
  flock -n 8 || exit 0
  while [[ ! -f "$R/STOP" ]];do
    if taskset -c 0-24 "$P" -u -m scripts.mm08.dispatch; then exit 0;fi
    "$P" -c 'from scripts.mm08.io8 import *;append(R/"queue/restarts.jsonl",identity())'
    sleep 15
  done
  exit 0
fi
exec 9>"$R/launch.lock"
flock 9
[[ ! -f "$R/STOP" ]] || exit 0
"$P" -m scripts.mm08.test_core
"$P" -m scripts.mm08.splits
"$P" -m scripts.mm08.plan
line="exec bash scripts/mm08/session.sh worker >>$R/logs/native.log 2>&1"
if ! tmux has-session -t "=$S" 2>/dev/null; then
  tmux new-session -d -s "$S" -n native -c "$PWD" "$line" 9>&-
elif ! tmux list-windows -t "$S" -F '#W' | grep -Fxq native; then
  tmux new-window -d -t "$S" -n native -c "$PWD" "$line" 9>&-
elif [[ "$(tmux display-message -p -t "$S:native" '#{pane_dead}')" == 1 ]];then
  tmux respawn-pane -t "$S:native" -c "$PWD" "$line" 9>&-
fi
tmux list-panes -s -t "$S" -F '#W #{pane_pid} #{pane_dead}'

