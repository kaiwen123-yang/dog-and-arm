set -e
source /root/autodl-tmp/mm10-replan-20261211/env.sh
export T=/root/autodl-tmp/iros-train-20261212-01a26974
export CUDA_VISIBLE_DEVICES='' LP_NUM_THREADS=1 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export PYTHONPATH="$T/src:$PYTHONPATH"
test "$(git rev-parse HEAD)" = 377938e5b0c9246d6e9b3c1adc3dd39856c56a2d
test -z "$(git diff --name-only HEAD -- scripts learning sim config)"
cd "$T/src"
sha256sum -c inputs.sha256
cd /root/autodl-tmp/dog-and-arm-mm10-replan
