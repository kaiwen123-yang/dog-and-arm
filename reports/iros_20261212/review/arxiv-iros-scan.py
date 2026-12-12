import re,subprocess,html,time,json,collections,pathlib,hashlib,sys
sys.stdout.reconfigure(encoding='utf8')
out={}
page=[]
for tag in ['2026-11','2026-12']:
    for i in range(3):
        if page:time.sleep(3.3)
        url='https://arxiv.org/list/cs.RO/'+tag+('?show=2000' if i==0 else f'?skip={i*2000}&show=2000')
        src=subprocess.check_output(['curl.exe','-sfL','--retry','2',url]).decode()
        n=0
        for rec in re.split(r'<dt[ >]',src)[1:]:
            u=re.search(r'/abs/(\d{4}\.\d+)',rec)
            v=re.search(r'Title:</span>\s*(.*?)\s*</div>',rec,re.S)
            if u and v:
                out[u.group(1)]=html.unescape(re.sub(r'\s+',' ',re.sub('<.*?>','',v.group(1))));n+=1
        page.append([url,n,re.findall(r'Total of ([0-9]+) entries',src),hashlib.sha256(src.encode()).hexdigest()]);print(page[-1],flush=True)
        if n<2000:break
ts=r"\bdoors?\b|door.?opening|regrasp|hinge|articulated object|articulated manipulat|loco.?manipulat|mobile manipulat|legged manipulat|base (placement|pose|position)|friction|slip|grasp stabil|impedance|admittance|compliance|compliant|contact.rich|force|load.estimat|in.?contact|contact.?aware|contact.?mode|failure recovery|failure predict|failures?|actuation limits?|whole.body control|grasp maintenance|progress.estimat"
rec={k:t for k,t in out.items() if re.search(ts,t,re.I)}
print('total',len(out),'matched',len(rec))
for k,t in sorted(rec.items()):
    if k>'2611.15900':print(k,t)
pathlib.Path(__file__).with_name('arxiv-iros-20261212.json').write_text(json.dumps({'feed':page,'title_regex':ts,'n':len(out),'unique_matched':len(rec),'matched':rec},ensure_ascii=False,indent=2),encoding='utf8')
