#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
W=/root/autodl-tmp/dog-and-arm-mm07
R=/root/autodl-tmp/mm07-20261203
S=dog-arm-mm07-20261203
P=/root/autodl-tmp/.mm04-py312/bin/python
[[ "$PWD" == "$W" ]]
export PYTHONPATH="$W:$W/scripts" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-status}" in
 status) exec "$P" -m scripts.mm07.status ;;
 start|resume) ;;
 *) exit 2 ;;
esac
exec 9>"$R/F/launcher.lock"
flock 9
[[ ! -f "$R/STOP" && ! -f "$R/F/complete.json" ]] || { "$P" -m scripts.mm07.status; exit 0; }
"$P" - <<'PY'
from scripts.mm07.common import ROOT,REG,REG_PATH,read,digest
from scripts.mm07.budget import init,sweep
s=read(ROOT/"identity.json")
assert s["run_id"]==REG["run_id"] and s["registration_sha256"]==digest(REG_PATH) and s["root"]==str(ROOT)
init();sweep()
PY
component(){ "$P" -c 'import json,sys; print(json.load(open(sys.argv[1]))["path"])' "$R/components/$1.json"; }
ensure(){
 local title=$1 location=$2 module=$3 args=$4 extra=$5
 local line="$extra export PYTHONPATH='$location:$location/scripts' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl; exec $P -u -m scripts.mm07.$module $args >>'$R/logs/$title.log' 2>&1"
 if ! tmux has-session -t "=$S" 2>/dev/null; then tmux new-session -d -s "$S" -n "$title" -c "$location" "$line" 9>&-
 elif ! tmux list-windows -t "$S" -F '#W' | grep -Fxq "$title"; then tmux new-window -d -t "$S" -n "$title" -c "$location" "$line" 9>&-
 elif [[ "$(tmux display-message -p -t "$S:$title" '#{pane_dead}')" == 1 ]]; then tmux respawn-pane -t "$S:$title" -c "$location" "$line" 9>&-
 fi
}
ensure inference "$(component native1)" inference "" ""
ensure publication "$(component publisher-mode)" publish watch "source /etc/network_turbo >/dev/null 2>&1;"
ensure coordinator "$(component production)" controller "" ""
ensure assets "$(component assets)" assets "" ""
if [[ ! -f "$R/F/functional-service-finished" ]]; then
 loc="$(component admission)"
 if ! tmux list-windows -t "$S" -F '#W' | grep -Fxq functional; then
   tmux new-window -d -t "$S" -n functional -c "$loc" "export PYTHONPATH='$loc:$loc/scripts' OPENBLAS_NUM_THREADS=1; $P -u -m scripts.mm07.admit functional functional L5-functional 1 0 1.5 0 >>'$R/logs/functional.log' 2>&1 && touch '$R/F/functional-service-finished'" 9>&-
 fi
fi
tmux list-windows -t "$S" -F '#W pid=#{pane_pid} dead=#{pane_dead}'
