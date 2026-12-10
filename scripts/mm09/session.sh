#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
umask 077
R=/root/autodl-tmp/mm09-20261210
S=dog-arm-mm09-20261210
export PATH="/root/autodl-tmp/.mm04-py312/bin:$PATH" PYTHONPATH="$PWD:$PWD/scripts"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
mkdir -p "$R"/{logs,queue,jobs,seals,release,outbox}
if [[ "${1:-}" == supervise ]];then
    exec 8>"$R/supervisor.lock"
    flock -n 8 || exit 0
    while true;do
        if python -m scripts.mm09.coordinator;then exit 0;fi
        date -Is >> "$R/logs/restart.log"
        sleep 3
    done
fi
if [[ "${1:-}" != start-or-resume ]];then echo 'usage: bash scripts/mm09/session.sh start-or-resume';exit 2;fi
exec 9>"$R/launch.lock";flock 9
launch="exec bash scripts/mm09/session.sh supervise >>$R/logs/coordinator.log 2>&1"
if ! tmux has-session -t "=$S" 2>/dev/null;then
    test "$(git branch --show-current)" = mm09-run-20261210
    python -m scripts.mm09.common
    python -m unittest discover -s scripts/mm09 -p 'test_*.py' -v >"$R/logs/tests.log" 2>&1
    python -m scripts.mm09.preflight
    python -c 'from scripts.mm09.common import *;emit(R/"queue/launch.json",controller=ident(int(sys.argv[1])),shell=ident(int(sys.argv[2])),revision=git("rev-parse","HEAD"))' "$PPID" "$$"
    tmux new-session -d -s "$S" -n controller -c "$PWD" "$launch" 9>&-
elif ! tmux list-windows -t "$S" -F '#W' | grep -Fxq controller;then
    tmux new-window -d -t "$S" -n controller -c "$PWD" "$launch" 9>&-
elif [[ "$(tmux display-message -p -t "$S:controller" '#{pane_dead}')" == 1 ]];then
    tmux respawn-pane -t "$S:controller" -c "$PWD" "$launch" 9>&-
fi
tmux list-panes -s -t "$S" -F '#{session_name} #{session_id} #W #{pane_id} #{pane_pid} #{pane_dead}'
