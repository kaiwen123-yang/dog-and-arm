from itertools import product
tasks=['pull25','pull15','push25','push15']
def initial():
 return ['domain-'+split+'-'+task+'-00-nominal' for task in tasks for split in ('train','dev')]
def ready(done,issued):
 start=initial()
 train=[k for k in start if '-train-' in k]
 ids=['4101','4102','4103']
 fits=['force-nominal-train-'+i for i in ids]
 evs=['force-nominal-eval-'+i for i in ids]
 if all(k in done for k in train):
  for fit,e in zip(fits,evs):
   yield fit
   if fit in done and all(k in done for k in start): yield e
 if all(k in done for k in evs):yield 'force-nominal-summary'
 pilot=['abc_00_B','abc_01_C','abc_00_C']
 for k in [*start[:2],*pilot[:2],*start[2:],*pilot[2:]]:yield k
 if all(k in done for k in start):
  for x in ['low_carry','high_carry','friction','damping']:yield 'domain-train-pull25-00-'+x
 ids=['abc_%02d_%s'%(i,x) for i,x in product(range(12),['A','B','C','AB','AC','BC','ABC'])]
 if all(k in done for k in pilot):yield from ids
 if all(k in done for k in ids):yield 'abc_gate'
 if done.get('abc_gate',{}).get('selected'):
  for i in range(24):
   k='abc_fresh_%02d_K'%i
   yield k
   if k in done:yield 'abc_fresh_%02d_selected'%i
  if all('abc_fresh_%02d_selected'%i in done for i in range(24)):yield 'abc_report'
