set -e
source /root/autodl-tmp/iros-track-20261212-01a26974/src/env.sh
export W=/root/autodl-tmp/iros-stages-20261212-01a26974
export PYTHONPATH="$W/src:$PYTHONPATH"
export DECID=IROS-D003 DECSHA=2841f9df2e027507e1732bb9c91834ad15d58887f24bfaf24b6213d1413ef436
test "$(sha256sum "$W/src/D003.json" | cut -d' ' -f1)" = "$DECSHA"
