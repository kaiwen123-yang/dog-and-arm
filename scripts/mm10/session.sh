#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
umask 077
R=/root/autodl-tmp/mm10-replan-20261211
S=dog-arm-mm10-replan-20261211
export PATH=/root/autodl-tmp/.mm04-py312/bin:$PATH PYTHONPATH="$PWD:$PWD/scripts"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
if [[ "${1:-plan}" == plan ]];then exec python -m scripts.mm10.run --plan;fi
source /etc/network_turbo >/dev/null 2>&1
export GIT_SSH_COMMAND="$(git config --get core.sshCommand) -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3"
export GIT_TERMINAL_PROMPT=0
mkdir -p "$R"/{logs,queue,audit,outbox,events,storage,jobs}
case "$1" in
 supervise)
    name="$2"
    exec 8>"$R/queue/$name.supervisor.lock"
    flock -n 8 || exit 0
    while :;do
        case "$name" in
          controller-v2)
            if [[ -e "$R/queue/terminal.json" ]];then exit 0;fi
            if [[ -e "$R/queue/r2-reload" ]];then sleep 3;continue;fi
            if python -u -m scripts.mm10.revisions.live controller 8>&-;then exit 0;fi ;;
          controller)
            if [[ -e "$R/queue/terminal.json" ]];then exit 0;fi
            if [[ -e "$R/rollover" ]];then sleep 3;continue;fi
            if python -u -m scripts.mm10.runtime10 controller 8>&-;then exit 0;fi ;;
          daily|publisher)
            if nice -n 12 python -u -m "scripts.mm10.$name" 8>&-;then exit 0;fi ;;
          *) exit 2 ;;
        esac
        echo "$(date -Is) $name confirmed exit. Recovering by process identity." >> "$R/logs/restarts.log"
        sleep 3
    done ;;
 start-or-resume)
    exec 9>"$R/queue/launch.lock";flock 9
    test "$(git branch --show-current)" = mm10-run-20261211
    if [[ ! -e "$R/pin.json" ]];then python -m scripts.mm10.runtime10 init;fi
    if [[ ! -e "$R/audit/launcher.json" ]];then
       python -c 'from scripts.mm10.runtime10 import *;emit(R/"audit/launcher.json",owner=ident(int(sys.argv[1])),shell=ident(int(sys.argv[2])))' "$PPID" "$$"
    fi
    controller=controller
    if [[ -e "$R/pins/command-v2.json" && -e "$R/rollover" ]];then controller=controller-v2;fi
    for service in "$controller" daily publisher;do
        if [[ $service == controller* && ( -e "$R/queue/terminal.json" || -e "$R/STOP" ) ]];then continue;fi
        if [[ $service != controller* && ! -f "scripts/mm10/$service.py" ]];then continue;fi
        cmd="exec bash scripts/mm10/session.sh supervise $service >>$R/logs/$service.log 2>&1"
        if ! tmux has-session -t "=$S" 2>/dev/null;then
            tmux new-session -d -s "$S" -n "$service" -c "$PWD" "$cmd" 9>&-
        elif ! tmux list-windows -t "$S" -F '#W' | grep -Fxq "$service";then
            tmux new-window -d -t "$S" -n "$service" -c "$PWD" "$cmd" 9>&-
        elif [[ "$(tmux display-message -p -t "$S:$service" '#{pane_dead}')" == 1 ]];then
            tmux respawn-pane -t "$S:$service" -c "$PWD" "$cmd" 9>&-
        fi
    done
    tmux list-panes -s -t "$S" -F '#S #W #{pane_id} #{pane_pid} #{pane_dead}' ;;
 *) exit 2 ;;
esac
