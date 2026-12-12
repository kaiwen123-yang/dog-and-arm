"""D004 admission. Read and authenticate original physical evidence before any dispatch."""
import os,json,hashlib,sys
from pathlib import Path
import stage as st
from stage import rt, V, W, T, read, put, mj, torch, np
S=Path(__file__).parent
d=read(S/'decision.json')
assert d['action']=='start' and d['decision_id']==os.environ['DECID'] and rt.sha(S/'decision.json')==os.environ['DECSHA']
assert d['source_commit']==st.rev and not d['real_hardware'] and not d['formal_tests']
assert rt.sha(S/'domain_design.csv')==d['domain']['csv_sha256']
assert rt.sha(S/'panel.json')==d['abc']['k_table_sha256']
assert rt.sha(S/'factors.py')==d['abc']['draft_sha256']
assert rt.sha(S/'d002.json')==rt.sha(V/'verified.json')=='ed435b4cd81a8b55eda3f1a29e0c2c4c1ad26cb921dcba85baa2da2432661909'
assert rt.sha(T/'verified.json')==read(V/'verified.json')['base']
assert all(rt.sha(V/'src'/p)==h for p,h in read(V/'verified.json')['sources'].items())
assert all(rt.sha(T/'src'/p)==h for p,h in st.dec['evidence']['depth_geometry_reference_sha256'].items())
assert not os.environ['CUDA_VISIBLE_DEVICES'] and mj.__version__=='3.3.0'
assert not torch.cuda.is_initialized() and torch.get_num_threads()==1
out=[]
for k in read(S/'panel.json')['K']:
 p=V/k['origin']
 z=p/k['key']
 job=read(z/'result.json')
 plan=read(p/'plan.json')
 assert job['trace']==k['trace']==rt.sha(z/'trace.npz')
 assert job['plan']==rt.sha(p/'plan.json') and job['root']==k['root'] and job['full']==k['full']
 assert plan['mm10']==rt.source()
 assert job['job']['controller']=='K' and job['job']['load']==k['load']
 with np.load(z/'trace.npz',allow_pickle=False) as a:
  assert len(a['signals'])==job['steps'] and np.isfinite(a['signals']).all()
  assert np.array_equal(a['control'][:,-9:].astype('f'),a['applied'].astype('f'))
  out.append(dict(key=k['key'],panel=k['origin'],root=k['root'],trace=k['trace'],fields=a.files,historical_steps=job['steps'],E12=k['full']))
assert len(out)==12 and len({a['root'] for a in out})==4 and sum(a['E12'] for a in out)==6
put(Path(sys.argv[2])/'result.json',dict(physics_steps=0,training_updates=0,sources=read(V/'verified.json')['sources'],source=st.rev,mm10=rt.source(),mujoco=mj.__version__,torch=torch.__version__,K=out,D003_recovery=read(W/'recovery/state.json')['done'],D003_E=read(W/'checks/E-summary.json')['read_only']))
