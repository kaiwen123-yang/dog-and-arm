"""Admit the queued seed's original D23 group while its two siblings are inside native CF32."""
from pathlib import Path
import collections,fcntl,json,os,subprocess,sys,time,xml.etree.ElementTree as ET
from scripts.multimodal.mm03_b_rounds import fit_round
from scripts.multimodal.mm03_b_parallel import GIB,GPU_HEADROOM,HOST_HEADROOM,estimated_row_bytes,host_memory
from scripts.multimodal.mm03_elastic import busy,native_pools,eight_compute_headroom
from scripts.multimodal.mm03_launch import alive,read,write,now,pid_stamp
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def admission(number):
    folder=ROOT/f'B/rounds/r{number:02d}';cap=read(folder/'phase_capacity.json');b=read(ROOT/'status/B.json')
    cfg=read(ROOT/'resources/worker_targets.json');selection=read(ROOT/'C/selection.json')
    if (not alive(b) or selection.get('selected_model_variant')!='CF32' or (ROOT/'B/candidate_freeze.json').exists()
            or cap.get('slots')!=2 or not cap.get('verified_indexed_wm_budget') or cap.get('native_workers_per_seed')!=6
            or cfg.get('B_CF')!=6 or cfg.get('workers',cfg).get('B_CF')!=6 or busy(ROOT)):
        return None
    # Every original seed must share this immutable pool and only its own seed
    # group can take its optimizer lock. The added group has no native objective.
    ids=(1701,1702,1703);seeds={};pools=native_pools(ROOT)
    for seed in ids:
        d=folder/f'H9-WM/seed{seed}/paired';f=d/'native_pool_processes.jsonl'
        if not f.is_file():continue
        for ln in f.read_text().splitlines()[::-1]:
            row=json.loads(ln);pid=row['optimizer_pid']
            if pid in pools:
                seeds[seed]=(pid,pools[pid]);break
    if len(pools)!=2 or len(seeds)!=2 or any(len(children)!=6 for pid,children in seeds.values()):return None
    target=next(iter(set(ids)-set(seeds)))
    if (folder/f'wm/seed{target}/spec.json').exists() or (folder/f'D23/seed{target}/paired/receipt.json').exists():return None
    for pidfile in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=pidfile.read_bytes().split(b'\0')
        except OSError:continue
        if b'scripts.multimodal.mm03_b_train' in args and any(os.fsencode(str(folder)+'/') in a and f'/seed{target}/'.encode() in a for a in args):return None
    paid={s:read(folder/f'H9-WM/seed{s}/paired/progress.json').get('paid',0) for s in seeds}
    if any(x<16 or x>=365 for x in paid.values()):return None
    load,gpu_sample,cores=eight_compute_headroom(ROOT)
    if load is None or load>cores-2:return None
    root=ET.fromstring(subprocess.check_output(['nvidia-smi','-i','0','-q','-x']))
    memory={int(n.findtext('pid')):int(n.findtext('used_memory').split()[0])*2**20
            for n in root.findall('.//process_info') if n.findtext('pid','').isdigit() and n.findtext('used_memory','').endswith('MiB')}
    free=int(root.findtext('.//fb_memory_usage/free').split()[0])*2**20
    table=estimated_row_bytes(0,cap['source_decision_rows'])
    limit_host=table+4*GIB+6*(5*GIB//2)
    plain_gpu=table+max(GPU_WORK,cap['bridge_workspace_bound_bytes'])
    limit_gpu=max(plain_gpu,table+3*GIB+6*(3*GIB//2))
    extra_host=table+4*GIB;extra_gpu=max(plain_gpu,cap['wm_admission_gpu_bytes'])
    # At most TWO native pools can exist while the third seed is locked to D23.
    # MM03's elastic loan requires exactly three live native pools. In project
    # configuration the two incumbent pools remain at six until the helper exits.
    host_remaining=gpu_remaining=0;owned={}
    for seed,(parent,children) in seeds.items():
        gpu=anon=0
        for pid in [parent,*children]:
            if pid not in memory:return None
            st=Path('/proc',str(pid),'smaps_rollup')
            try:v=next(line for line in st.read_text().splitlines() if line.startswith('Pss_Anon:'))
            except (OSError,StopIteration):return None
            anon+=int(v.split()[1])*1024;gpu+=memory[pid]
        owned[seed]=dict(parent=parent,stamp=pid_stamp(parent),workers=children,host_anon_bytes=anon,gpu_bytes=gpu)
        host_remaining+=max(0,limit_host-anon);gpu_remaining+=max(0,limit_gpu-gpu)
    host=host_memory()[1];need_host=host_remaining+extra_host+HOST_HEADROOM;need_gpu=gpu_remaining+extra_gpu+GPU_HEADROOM
    start_host=2*limit_host+extra_host+HOST_HEADROOM;start_gpu=2*limit_gpu+extra_gpu+GPU_HEADROOM
    static_ok=cap['host_available_bytes']>=start_host and cap['gpu_free_bytes']>=start_gpu
    report=dict(at=now(),round=number,target=target,paid={str(k):v for k,v in paid.items()},owned=owned,observed_cpu_cores=load,
        static_capacity_ok=static_ok,initial_required_GiB=[start_host/GIB,start_gpu/GIB],initial_available_GiB=[cap['host_available_bytes']/GIB,cap['gpu_free_bytes']/GIB],
        measured_required_GiB=[need_host/GIB,need_gpu/GIB],measured_available_GiB=[host/GIB,free/GIB],live_capacity_ok=host>=need_host and free>=need_gpu)
    return report
GPU_WORK=6*GIB
def run(number):
    path=OUT/f'background_d23_r{number}.json'
    with (OUT/f'background_d23_r{number}.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.exists():return
        last=None
        for sample in range(3):
            last=admission(number)
            if last is None or not last['static_capacity_ok'] or not last['live_capacity_ok']:
                write(OUT/f'background_declined_r{number}.json',dict(at=now(),sample=last,reason='Keep the normal queue when admission is insufficient'));return
            if sample<2:time.sleep(1)
        target=last['target'];folder=ROOT/f'B/rounds/r{number}';rec=folder/f'D23/seed{target}/paired/receipt.json'
        assert not rec.exists() and read(ROOT/'resources/worker_targets.json')['B_CF']==6
        argv=read(ROOT/'status/B.json')['argv'];width=int(argv[argv.index('--workers')+1]) if '--workers' in argv else 4
        write(OUT/f'background_admitted_r{number}.json',last)
        # fit_round freezes the same stage group as the normal launcher. All
        # writers recheck durable receipts under the project's existing seed lock.
        begin=time.time();out=fit_round(ROOT,number,'D23',target,width,'C0');finish=time.time()
        files={k:out.parent/k/'receipt.json' for k in ('bc','bridge','paired')};files['wm']=folder/f'wm/seed{target}/receipt.json'
        samples={k:read(f) for k,f in files.items()};assert all(z['paid']==z['retained'] for z in samples.values())
        incumbent=[]
        for seed in (int(x) for x in last['paid']):
            f=folder/f'H9-WM/seed{seed}/paired/receipt.json'
            if f.is_file():incumbent.append(f.stat().st_mtime)
        cutoff=min(incumbent,default=finish)
        early={k:sum(1 for line in (f.parent/('applied_steps.txt' if k=='wm' else 'bridge_applied.jsonl' if k=='bridge' else 'applied.jsonl')).open()) for k,f in files.items() if f.stat().st_mtime<=cutoff}
        write(path,dict(at=now(),round=number,seed=target,method='D23',began_epoch=begin,ended_epoch=finish,
              group_seconds=finish-begin,completed_before_either_incumbent=early,additional_native_pools=0,receipts={k:{'file':str(files[k]),'paid':z['paid'],'retained':z['retained']} for k,z in samples.items()},extra_optimizer_updates=0,extra_native_steps=0))
if __name__=='__main__':run(int(sys.argv[1]))
