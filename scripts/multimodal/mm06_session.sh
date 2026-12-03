#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/multimodal/mm06_env.sh
session=dog-arm-mm06-20261203
case "${1:-status}" in
  status)
    "$MM06_PY" -m scripts.multimodal.mm06_account show
    tmux list-panes -s -t "$session" -F '#{session_name} #{window_name} pid=#{pane_pid} dead=#{pane_dead}' 2>/dev/null || true
    exit;;
  start|resume) ;;
  *) echo 'usage: mm06_session.sh start|resume|status' >&2; exit 2;;
esac
[[ "$(git branch --show-current)" == codex/mm06-execution ]]
[[ "$PWD" == /root/autodl-tmp/dog-and-arm-mm06 ]]
mkdir -p "$MM06_RUN/F" "$MM06_RUN/logs"
exec 8>"$MM06_RUN/F/launch.lock"; flock 8
"$MM06_PY" -m scripts.multimodal.mm06_cpu >/dev/null
"$MM06_PY" -m scripts.multimodal.mm06_provenance
cp scripts/multimodal/mm06_preparation.json "$MM06_RUN/F/preparation-jobs.swap"
mv "$MM06_RUN/F/preparation-jobs.swap" "$MM06_RUN/F/preparation-jobs.json"
window() {
  local name=$1 module=$2 args=$3
  local line
  if [[ $name == status ]]; then
    line='source scripts/multimodal/mm06_env.sh && exec "$MM06_PY" -u -m scripts.multimodal.mm06_account screen'
  elif [[ $name == publication ]]; then
    printf -v line 'source /etc/network_turbo >/dev/null 2>&1; source scripts/multimodal/mm06_env.sh && exec "$MM06_PY" -u -m scripts.multimodal.%s %s >>"$MM06_RUN/logs/%s.log" 2>&1' "$module" "$args" "$name"
  else
  printf -v line 'source scripts/multimodal/mm06_env.sh && exec "$MM06_PY" -u -m scripts.multimodal.%s %s >>"$MM06_RUN/logs/%s.log" 2>&1' "$module" "$args" "$name"
  fi
  if ! tmux has-session -t "$session" 2>/dev/null; then
    tmux new-session -d -s "$session" -n "$name" -c "$PWD" "$line"
  elif ! tmux list-windows -t "$session" -F '#{window_name}' | grep -Fxq "$name"; then
    tmux new-window -d -t "$session" -n "$name" -c "$PWD" "$line"
  elif [[ "$(tmux display-message -p -t "$session:$name" '#{pane_dead}')" == 1 ]]; then
    tmux respawn-pane -t "$session:$name" -c "$PWD" "$line"
  fi
}
if [[ ! -e "$MM06_RUN/F/workflow-complete.json" ]]; then
  window coordinator mm06_queue ''
  window resources mm06_account watch
fi
if [[ ! -e "$MM06_RUN/F/published-final.json" ]]; then window publication mm06_publish watch; fi
if [[ ! -e "$MM06_RUN/F/published-final.json" ]]; then
  window status mm06_account screen
  if [[ "$(tmux display-message -p -t "$session" '#{pane_dead}')" == 1 ]]; then tmux select-window -t "$session:status"; fi
fi
tmux list-windows -t "$session" -F '#{window_name} #{pane_dead}'

