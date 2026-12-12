#!/bin/bash
set -e
source /root/autodl-tmp/iros-d004-20261212/src/env.sh
export F=/root/autodl-tmp/iros-d005-20261212
export PYTHONPATH="$F/src:$PYTHONPATH" DECID=IROS-D005 DECSHA=1baab7030c61033a4bb8bfe284db956e38d28f39fc9ac6cc62fd804ef8801f8f
test "$(sha256sum "$F/src/decision.json" | cut -d' ' -f1)" = "$DECSHA"
test "$(sha256sum "$R/jobs/force-mixed-train-4101/body5.pt" | cut -d' ' -f1)" = fe34ef7d99a120385270b6fef33b1ec1909fee5dca311b207bb56f4df0ed0d67
test "$(sha256sum "$R/jobs/force-mixed-train-4101/body9.pt" | cut -d' ' -f1)" = dd7b55ad6109540d8f381f22ee65bd0ef7e5d799d457a6af0c14d89027e80608
