"""Decode Git objects in RAM, compare the exact time series and produce contact sheets only."""
import os,subprocess as sp,hashlib,json,io,pathlib as p,cv2,numpy as np,re,concurrent.futures as cf
cv2.setNumThreads(1);os.environ['GIT_NO_LAZY_FETCH']='1'
dest=p.Path(__file__).parent;ref='e517d0116ca7bbf00f53403e071e64f7b50564b7'
tree={v.split('\t')[1]:v.split()[2] for v in sp.check_output(['git','ls-tree','-r',ref]).decode().splitlines()}
paths=['p4/push_25/contact.mp4','p5/free_base_nominal/motion.mp4','p6/pull_01/motion.mp4','b0/contact_refresid_hold_margin_v2_native_pull_open_15/pull/open_15/nominal/episode.mp4','r6_h32_push15_full_1080p.mp4','warm_h9_pull15_1080p.mp4','mm03-r104-d23-1701.mp4','old-H9-formal-deepest.mp4','oracle-matched-overview-wrist.mp4','operation_station_drift-typical.mp4','mm08_20261210/videos/hybrid-3.mp4','legacy-overload.mp4','film-estimated-0016-movie.mp4','film-estimated-0003-movie.mp4','film-pilot-V1-A-c1-r1-test-0014-movie.mp4','film-hybrid-0069-movie.mp4','MM10-0069.mp4']
names=['P4','P5','P6','B0','MM02','MM03','MM04','MM05','MM06','MM07','MM08a','MM08b','MM09_16','MM09_03','MM09_14','MM09_69','MM10_69']
ts={'MM09_16':[2,14,25.32,26.44,27.56],'MM09_03':[10.92,18.52,19.4,34.84,59.6],'MM09_14':[10.32,15.12,17.96,18,18.16],'MM09_69':[2,17.24,18.96,20,20.12],'MM10_69':[1.52,1.72,2.88,2.92,6]}
def find(key):
 a=[t for t in tree if t.endswith('/'+key)]
 assert len(a)==1,(key,len(a))
 return a[0]
def load(key):
 path=find(key);oid=tree[path]
 b=sp.run(['git','cat-file','blob',oid],capture_output=True)
 if b.returncode:
  b=sp.run(['ssh','-o','BatchMode=yes','d54','cd /root/autodl-tmp/dog-and-arm-mm10-replan && GIT_NO_LAZY_FETCH=1 git cat-file blob '+oid],capture_output=True)
 if b.returncode:b=sp.run(['curl.exe','-sfL','--retry','2','https://raw.githubusercontent.com/kaiwen123-yang/dog-and-arm/'+ref+'/'+path],capture_output=True)
 b.check_returncode();data=b.stdout;assert hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()==oid
 return data
def extract(z):
 name,key=z
 data=load(key);fp=io.BytesIO(data);cap=cv2.VideoCapture(fp,cv2.CAP_FFMPEG,[])
 count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));hz=cap.get(cv2.CAP_PROP_FPS)
 assert cap.isOpened() and count>0
 indices=[min(count-1,round((x-(10.32 if name=='MM09_14' else 0))*hz)) for x in ts[name]] if name in ts else [round((count-1)*q) for q in [0,.3,.55,.83,1]]
 samples={};i=0
 while True:
  ok,m=cap.read()
  if not ok:break
  if i in indices:
   w=440 if name in ts else 290
   h=222 if name in ts else 166
   r=min(w/m.shape[1],h/m.shape[0]);z=cv2.resize(m,None,fx=r,fy=r,interpolation=cv2.INTER_AREA)
   tile=np.full((h+22,w,3),22,np.uint8);tile[22:22+z.shape[0],:z.shape[1]]=z
   cv2.putText(tile,'%s   #%d   %.3fs'%(name,i,i/hz+(10.32 if name=='MM09_14' else 0)),(5,16),cv2.FONT_HERSHEY_SIMPLEX,.46,(218,239,190),1,cv2.LINE_AA)
   samples[i]=tile
  i+=1
 cap.release()
 assert i==count
 row=dict(path=find(key),git=tree[find(key)],sha256=hashlib.sha256(data).hexdigest(),frames=i,fps=hz,indices=indices)
 print(name,i,flush=True)
 return name,row,np.hstack([samples[i] for i in indices])
rows={};tiles={}
with cf.ThreadPoolExecutor(3) as ex:
 futures={ex.submit(extract,z):z for z in zip(names,paths)}
 for job in cf.as_completed(futures):
  try:
   k,row,frames=job.result();rows[k]=row;tiles[k]=frames
  except Exception as err:print(futures[job],str(err),flush=True)
for tag,keys in [('历史视频',names[:12]),('交接与载荷',names[12:])]:
 if any(k in tiles for k in keys):(dest/(tag+'.jpg')).write_bytes(cv2.imencode('.jpg',np.vstack([tiles[k] for k in keys if k in tiles]),[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes())
waves={};data={}
for name,key in zip(names[12:16],paths[12:16]):
 k=key.replace('movie.mp4','loads.npz');wave=load(k);w=np.load(io.BytesIO(wave))['wave'];waves[name]=w
 t=np.arange(1,len(w)+1)/500+(10.32 if name=='MM09_14' else 0)
 near=w[:,1]<=.005;xy=w[:,6]<=.008;both=(w[:,4:6]>0).all(1)
 def segments(x):
  m=np.flatnonzero(np.diff(np.r_[False,x,False])).reshape(-1,2)
  return dict(count=int(x.sum()),max_ms=int(np.max(m[:,1]-m[:,0])*2) if len(m) else 0,first_s=float(t[m[0,0]]) if len(m) else None)
 data[name]=dict(sha256=hashlib.sha256(wave).hexdigest(),samples=len(w),near=segments(near),xy=segments(xy),overlap=segments(near&xy),both=segments(both),tcp_min_mm=float(w[:,1].min()*1000),max_net_N=float(w[:,3].max()),max_s=float(t[w[:,3].argmax()]),end_s=t[-1],end_force_N=float(w[-1,3]),before_N=float(w[-2,3]))
for j in range(3):
 wave=load('force-%d-069-force.npz'%j);w=np.load(io.BytesIO(wave))['wave']
 if not j:np.testing.assert_array_equal(waves['MM09_69'][-len(w):,[3,1,6,4,5]],w[:,[0,1,2,6,7]].astype('float32'))
 data['MM10_'+str(j)]=dict(sha256=hashlib.sha256(wave).hexdigest(),samples=len(w),peak=float(w[:,0].max()),last_five=w[-5:].tolist(),peaks_s=(1+w[:,0].argmax())/500.,limit_elapsed_ms=int(np.sum(w[:,0]>6))*2,pre_2882_impulse_Ns=float(np.sum(w[850:1441,0])*.002))
(dest/'video_readback.json').write_text(json.dumps(dict(videos=rows,waves=data),indent=1),encoding='utf8')
