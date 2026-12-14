"""Launch scoped stages from the D54 root. No global scheduling or environment changes."""
import os,sys
from pathlib import Path

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    if root!=Path('/root/autodl-tmp/iros-coord-20261214-2026'):raise SystemExit("D54 only")
    os.chdir(root)
    os.umask(0o077)
    env=dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',LP_NUM_THREADS='1',
               PYTHONPATH=str(root/'src')+':'+str(root/'parent'),PYTHONUTF8='1',
               PYTHONDONTWRITEBYTECODE='1',TZ='Asia/Shanghai',TMPDIR=str(root/'tmp'))
    env.pop("MM04_CONTACT_ROOT",None)
    name=sys.argv[1]
    if name not in ('pool54','pipeline','publish54','test_coord','summary54','preflight','train54'):raise ValueError(name)
    os.execvpe('ionice',['ionice','-c','3','nice','-n','19','chrt','-i','0',
        '/root/autodl-tmp/.mm04-py312/bin/python','-uB','src/'+name+'.py',*sys.argv[2:]],env)

