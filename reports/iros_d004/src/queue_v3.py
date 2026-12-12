"""D004 held-out actions, evaluation and terminal audit after the paired study."""
from queue_v2 import ready as paired
from domain_shift import ready as shifts, qualification
def ready(done,issued):
 yield from paired(done,issued)
 if not qualification(done):return
 pending=list(shifts(done))
 yield from pending
 if not pending:
  yield 'verify-domain'
  if all('force-%s-train-%s'%(p,i) in done for p in ('nominal','mixed') for i in (4101,4102,4103)):
   yield 'shifteval-summary'
 if 'abc_gate' in done:yield 'verify-abc'
 for panel in ('nominal','motion','environment','reference','mixed'):
  if 'force-'+panel+'-summary' in done:yield 'verify-'+panel
