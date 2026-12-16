"""Read the original accepted records and the audit-only recovery receipts."""
import soft_audit as a
import inspect
s=inspect.getsource(a.compare)
expr='watch[:,3]<.999999'
assert s.count(expr)==1
s=s.replace(expr,"watch[:,3]<(1. if q.get('audit_revision')=='first_not_unity' else .999999)")
exec(compile(s,'<audit-first-change>','exec'),a.__dict__)
if __name__=='__main__':
    assert __debug__
    a.main()
