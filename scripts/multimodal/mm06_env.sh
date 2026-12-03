# Source from the MM06 worktree root on D54.
export PYTHONPATH="$PWD:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUBLAS_WORKSPACE_CONFIG=:4096:8
export PATH=/root/miniconda3/bin:$PATH
export MM06_RUN=/root/autodl-tmp/mm06-20261203
export MM06_PY=/root/autodl-tmp/.mm04-py312/bin/python
