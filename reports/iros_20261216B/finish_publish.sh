#!/bin/bash
# Publish the verified data commit ID once, then confirm that the only changes are its receipt and daily log.
set -eu
umask 077
cd /root/autodl-tmp/iros-dynamic-20261216
exec 7>.ack-loop
flock -n 7 || exit 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' TZ=Asia/Shanghai
py=/root/autodl-tmp/.mm04-py312/bin/python
until test -s terminal.json;do sleep 27;done
exec 4>.publisher.lock
flock 4
"$py" -B - <<'PY'
import json,pathlib
P=pathlib.Path
src=P('terminal.json')
r=json.loads(src.read_bytes())
assert r['verified'] and r['final'] and r['total_records']==1394 and r['new_openings']==882 and r['total_steps']>0
p=P('delivery/published.json')
if not p.exists():
    t=p.with_suffix('.part')
    t.write_bytes(src.read_bytes())
    t.replace(p)
assert p.read_bytes()==src.read_bytes()
PY
until nice -n 15 "$py" -B publish_remote.py;do sleep 55;done
until "$py" -B - <<'PY'
from pathlib import Path as P
import json,re,os,subprocess
import publish_remote as w
a=json.loads(P('terminal.json').read_bytes())
s=json.loads(P('.publish/state.json').read_bytes())
assert not s['pending'] and s['count']==882
tip=w.tip()
assert s['head']==s['verified']==tip
def git(*args):
    return subprocess.check_output(w.command(w.DB,*args),env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_ALLOW_PROTOCOL=''))
assert git('rev-parse',tip+'^').decode().strip()==a['commit']
f=w.OUT+'delivery/published.json'
changed=git('diff-tree','--no-renames','--no-commit-id','-r','--name-only',a['commit'],tip).decode().splitlines()
assert f in changed and len(changed)==2 and any(re.fullmatch(r'logs/daily/\d{4}-\d\d-\d\d\.md',k)for k in changed)
assert git('show',tip+':'+f)==P('terminal.json').read_bytes()
receipt=dict(data=a['commit'],tip=tip,paths=changed,total=a['total_records'],steps=a['total_steps'],acknowledged=True)
t=P('tmp/published.part')
t.write_text(json.dumps(receipt,indent=1)+'\n')
t.replace('acknowledged.json')
print(receipt)
PY
do sleep 60;done
