#!/bin/bash
set -eu
source /root/autodl-tmp/iros-d004-20261212/src/env.sh
exec >>"$R/logs/handover.log" 2>&1
test ! -e "$R/STOP_AFTER_DRAIN"
test ! -e "$R/HOLD"
python -B - <<'PY'
import manager_v2 as m, queue_v2
from pathlib import Path
for x in m.S.glob('*.py'):compile(x.read_text(),str(x),'exec')
assert m.sha(m.S/'decision.json')==m.os.environ['DECSHA']
done={p.parent.name:m.read(p) for p in m.J.glob('*/result.json') if (p.parent/'issued.json').exists()}
assert queue_v2.qualify(done)
ids=list(queue_v2.ready(done,set(done)))
print(len(ids),ids[:12])
assert not (m.R/'frozen.json').exists()
m.put(m.R/'frozen.json',{p.name:m.sha(p) for p in m.S.glob('*') if p.is_file()})
PY
date
printf '%s\n' 'D004-transition-v2' > "$R/HOLD"
printf '%s\n' 'D004-transition-v2' > "$R/STOP_AFTER_DRAIN"
flock "$R/writer.lock" true
test "$(cat "$R/HOLD")" = D004-transition-v2
test "$(cat "$R/STOP_AFTER_DRAIN")" = D004-transition-v2
mv "$R/STOP_AFTER_DRAIN" "$R/logs/drain.v1"
mv "$R/HOLD" "$R/logs/handover.v1"
date
exec nice -n 8 python -B "$R/src/manager_v2.py" >>"$R/logs/writer.log" 2>&1
