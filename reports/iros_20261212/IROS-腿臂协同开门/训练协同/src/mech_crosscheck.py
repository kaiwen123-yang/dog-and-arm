"""Read-only cross-track root isolation check for one IROS development workspace."""
import hashlib
import json
from mech_plan import OUT,check,sha

def identity(draw):
    fields=[draw['side'],draw['goal'],draw['perturbation']]
    return hashlib.sha256(json.dumps(fields,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def signed_draws(rows):
    if isinstance(rows,dict):
        rows=list(rows.values())
    keys={identity(r) for r in rows}
    check(len(keys)==len(rows),'duplicate parent within one track')
    return keys

def crosscheck(folder):
    p=folder/'plan.json'
    own=signed_draws(json.loads(p.read_text(encoding='utf-8'))['native']['draws'])
    checked={}
    for parent in ('native1','native2','entry1','sup1'):
        q=folder.parent/parent/'plan.json'
        if not q.is_file():
            checked[parent]=dict(status='absent')
            continue
        other=signed_draws(json.loads(q.read_text(encoding='utf-8'))['scenes'])
        check(not own.intersection(other),'F1 development roots overlap '+parent)
        checked[parent]=dict(status='disjoint',reserved_roots=len(other),plan=sha(q))
    return dict(mech=sha(p),reserved_roots=len(own),peers=checked)

if __name__=='__main__':
    print(json.dumps(crosscheck(OUT),sort_keys=True))
