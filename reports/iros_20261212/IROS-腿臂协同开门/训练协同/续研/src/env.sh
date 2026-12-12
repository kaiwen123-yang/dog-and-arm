set -e
source /root/autodl-tmp/iros-train-20261212-01a26974/src/env_cpu.sh >/dev/null
export V=/root/autodl-tmp/iros-track-20261212-01a26974
export PYTHONPATH="$V/src:$PYTHONPATH"
test "$(sha256sum "$T/verified.json" | cut -d' ' -f1)" = 74406574db2c682a5fa60f63ef3101d5c2279b2b142fbe8ee47848ba706d8e18
test "$CUDA_VISIBLE_DEVICES" = ""
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
