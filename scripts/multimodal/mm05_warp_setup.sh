#!/usr/bin/env bash
set -euo pipefail
run=/root/autodl-tmp/mm05-20261202
venv=$run/F/warp-env
if ! test -x "$venv/bin/python"; then /root/miniconda3/bin/python -m venv --system-site-packages "$venv"; fi
if ! "$venv/bin/python" -c 'from importlib.metadata import version; assert [version(x) for x in ("mujoco","mujoco-warp","warp-lang")] == ["3.17.0","3.17.0","1.20.0"]' 2>/dev/null; then
    "$venv/bin/python" -m pip install 'mujoco==3.17.0' 'mujoco-warp==3.17.0' 'warp-lang==1.20.0'
fi
"$venv/bin/python" - <<'PY'
from pathlib import Path
import site
p=Path(site.getsitepackages()[0])/"mm05-training-runtime.pth"
p.write_text("/root/autodl-tmp/.mm04-py312/lib/python3.12/site-packages\n/root/autodl-tmp/dog-and-arm-b0/.venv/lib/python3.12/site-packages\n")
PY
