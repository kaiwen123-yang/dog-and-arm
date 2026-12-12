#!/bin/bash
# One-off transfer of the single writer only. Workers keep the entire episode budget.
set -eu
source /root/autodl-tmp/iros-d004-20261212/src/env.sh
exec >>"$R/logs/next-stage.log" 2>&1
test ! -e "$R/STOP_AFTER_DRAIN"
test ! -e "$R/HOLD"
python -B - <<'PY'
import manager_v3 as m,queue_v3
assert not (m.R/'frozen-v3.json').exists()
frozen=m.read(m.R/'frozen.json')
assert all(m.sha(m.S/k)==v for k,v in frozen.items())
for x in m.S.glob('*.py'):compile(x.read_text(),str(x),'exec')
for n in ('verify_run.py','domain_shift.py','shifteval_run.py','force_sensitivity.py'):assert (m.S/n).is_file()
assert m.sha(m.S/'decision.json')==m.os.environ['DECSHA']
done={p.stem:m.read(m.J/p.stem/'result.json') for p in (m.R/'receipts').glob('*.json')}
assert queue_v3.qualification(done)
pending=set(queue_v3.ready(done,set(done)))-set(done)
assert 'domain-shift_dev-pull15-00-nominal' in pending
m.put(m.R/'frozen-v3.json',{p.name:m.sha(p) for p in m.S.glob('*') if p.is_file()})
print(len(done),len(pending))
PY
date
printf '%s\n' 'D004-transition-v3' > "$R/HOLD"
printf '%s\n' 'D004-transition-v3' > "$R/STOP_AFTER_DRAIN"
flock "$R/writer.lock" true
test "$(cat "$R/HOLD")" = D004-transition-v3
test "$(cat "$R/STOP_AFTER_DRAIN")" = D004-transition-v3
mv "$R/STOP_AFTER_DRAIN" "$R/logs/drain.v2"
mv "$R/HOLD" "$R/logs/handover.v2"
touch "$R/verify.ready" "$R/shifteval.ready"
date
exec nice -n 8 python -B "$R/src/manager_v3.py" >>"$R/logs/writer.log" 2>&1
