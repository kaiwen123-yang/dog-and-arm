#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
run=/root/autodl-tmp/mm05-20261202
session=dog-arm-mm05-20261202
py=/root/autodl-tmp/.mm04-py312/bin/python
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUBLAS_WORKSPACE_CONFIG=:4096:8
export PATH=/root/miniconda3/bin:$PATH
mkdir -p "$run/logs"
case "${1:-start}" in
  status) "$py" -m scripts.multimodal.mm05_recovery status; exit;;
  start|resume)
    if [[ ${1:-start} == resume ]]; then "$py" -m scripts.multimodal.mm05_recovery resume; fi
    if ! tmux has-session -t "=$session" 2>/dev/null; then
      printf -v line 'cd %q && exec bash %q worker >>%q 2>&1' "$PWD" "$PWD/scripts/multimodal/mm05_session.sh" "$run/logs/coordinator.log"
      tmux new-session -d -s "$session" -n supervisor "$line"
    fi
    tmux list-panes -t "=$session" -F '#{session_name} #{pane_pid} #{pane_dead}';;
  worker) exec "$py" -u -m scripts.multimodal.mm05_dispatch run;;
  *) exit 2;;
esac
