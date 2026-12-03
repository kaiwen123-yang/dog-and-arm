#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/multimodal/obs_env.sh
root=/root/autodl-tmp/mm06-obs-20261203
session=dog-arm-mm06-obs-20261203
[[ "$PWD" == /root/autodl-tmp/dog-and-arm-mm06-obs ]]
[[ "$(git branch --show-current)" == codex/mm06-observability ]]
case "${1:-status}" in
 status) exec "$MMOBS_PY" -m scripts.multimodal.obs_status --root "$root" status;;
 start|resume) ;;
 *) exit 2;;
esac
[[ -e "$root/handoff/old_work_drained.json" && -e "$root/runtime.json" ]]
exec 8>"$root/F/launcher.lock"; flock 8
ensure() {
 local win=$1 line=$2
 if ! tmux has-session -t "$session" 2>/dev/null; then
    tmux new-session -d -s "$session" -n "$win" -c "$PWD" "$line"
 elif ! tmux list-windows -t "$session" -F '#{window_name}' | grep -Fxq "$win"; then
    tmux new-window -d -t "$session" -n "$win" -c "$PWD" "$line"
 elif [[ "$(tmux display-message -p -t "$session:$win" '#{pane_dead}')" == 1 ]]; then
    tmux respawn-pane -t "$session:$win" -c "$PWD" "$line"
 fi
}
if [[ ! -e "$root/F/complete.json" ]]; then
 ensure coordinator "source scripts/multimodal/obs_env.sh && exec $MMOBS_PY -u -m scripts.multimodal.obs_dispatch --root $root >>$root/logs/coordinator.log 2>&1"
 ensure resources "source scripts/multimodal/obs_env.sh && exec $MMOBS_PY -u -m scripts.multimodal.obs_status --root $root resources >>$root/logs/resources.log 2>&1"
fi
ensure publication "source /etc/network_turbo >/dev/null 2>&1; source scripts/multimodal/obs_env.sh && exec $MMOBS_PY -u -m scripts.multimodal.obs_publish --root $root --watch >>$root/logs/publication.log 2>&1"
ensure live "source scripts/multimodal/obs_env.sh && exec $MMOBS_PY -u -m scripts.multimodal.obs_status --root $root screen"
tmux select-window -t "$session:live"
tmux list-windows -t "$session" -F '#{window_name} pid=#{pane_pid} dead=#{pane_dead}'

