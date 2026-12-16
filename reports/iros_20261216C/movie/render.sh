#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0 __GL_SHADER_DISK_CACHE=0 MESA_SHADER_CACHE_DISABLE=true
export TMPDIR="$PWD" HOME="$PWD"
exec taskset -c 207 ionice -c 3 nice -n 19 chrt -i 0 /root/autodl-tmp/.mm04-py312/bin/python -Bu movie.py "$@"
