import pathlib as pl, subprocess as sp, json, hashlib
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw,ImageFont
from io import BytesIO
v=pl.Path("results/multimodal/mm07_20261203/videos")
o=pl.Path('results/planning/mm08_20261210/video');o.mkdir(parents=True,exist_ok=True)
def proc(f):
 m=json.loads(f.with_suffix('.json').read_text()); assert hashlib.sha256(f.read_bytes()).hexdigest()==m['sha256']
 n=m['frames']; rate=m['fps']; picks=sorted(set([0,round(n*.20),round(n*.40),round(n*.60),round(n*.8),n-1]+[min(n-1,round(x['time_s']*rate)) for x in m['events']]))
 expr='+'.join('eq(n\\,%d)'%x for x in picks)
 data=sp.check_output(['ffmpeg','-v','error','-xerror','-threads','2','-i',str(f),'-vf',f'select={expr},scale=640:360','-fps_mode','passthrough','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-'])
 assert len(data)==len(picks)*640*360*3
 out=Image.new('RGB',(1280,((len(picks)+1)//2)*384),(12,23,34)); d=ImageDraw.Draw(out);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
 for i,k in enumerate(picks):
  s=640*360*3;im=Image.frombytes('RGB',(640,360),data[i*s:(i+1)*s]);x,y=i%2*640,i//2*384;out.paste(im,(x,y+24));d.text((x+9,y+2),f"{m['role']}   {k/rate:.2f} s   #{k}",font=font,fill=(238,245,255))
 out.save(o/(f.stem+'.jpg'),quality=88)
 z={k:m[k] for k in ['role','source_case','draw','sha256','policy_sha','frames','physical_duration_s','fps','first_failure']};z.update(path=str(f),inspected_frames=picks,events=[(e['phase'],e['time_s'])for e in m['events']]);return z
with ThreadPoolExecutor(3) as ex: res=list(ex.map(proc,sorted(v.glob('*.mp4'))))
(o/'sources.json').write_text(json.dumps(res,indent=2)+'\n')
print([(r['role'],r['frames'],r['events'],r['first_failure']['tcp_handle_m'],r['first_failure']['station_error_m']) for r in res])
