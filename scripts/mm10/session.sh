#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
umask 077
export PATH="/root/autodl-tmp/.mm04-py312/bin:$PATH" PYTHONPATH="$PWD:$PWD/scripts"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
S=dog-arm-mm10-probes-20261211
R=/root/autodl-tmp/mm10-probes-20261211
case "${1:-plan}" in
    plan) exec python -m scripts.mm10.run --plan ;;
    worker) exec python -m scripts.mm10.run --run --workers "${MM10_WORKERS:-22}" --gpuslots "${MM10_GPU_SLOTS:-3}" >>"$R/session.log" 2>&1 ;;
    start-or-resume)
        test -f /root/autodl-tmp/mm09-20261210/lock.json
        mkdir -p "$R"
        if tmux has-session -t "=$S" 2>/dev/null; then tmux list-panes -t "$S"; exit 0; fi
        tmux new-session -d -s "$S" -c "$PWD" -e "MM10_WORKERS=${MM10_WORKERS:-22}" -e "MM10_GPU_SLOTS=${MM10_GPU_SLOTS:-3}" 'exec bash scripts/mm10/session.sh worker'
        ;;
    *) echo 'plan | start-or-resume'; exit 2 ;;
esac
