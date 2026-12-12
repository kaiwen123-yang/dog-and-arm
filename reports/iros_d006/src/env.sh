#!/bin/bash
set -e
source /root/autodl-tmp/iros-d005-20261212/src/env.sh
export G=/root/autodl-tmp/iros-d006-20261212
export PYTHONPATH="$G/src:$PYTHONPATH" DECID=IROS-D006 DECSHA=1ebc9600366180a9dcb44354d8e01980b15150ad33625749873dc58d42a14fca
test "$(sha256sum "$G/src/decision.json" | cut -d' ' -f1)" = "$DECSHA"
