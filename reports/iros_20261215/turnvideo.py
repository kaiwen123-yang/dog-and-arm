"""Presentation layer for the matched OPEN-phase comparison, no simulation."""
from pathlib import Path
import sys
from PIL import Image,ImageFont,ImageDraw
scene=int(sys.argv.pop(1))
assert scene in (92,93)
strings=[
'93 号高阻拉门    /    转向对照','A   后退并右转 4°','B   后退并左转 4°','同一初态，两种转向，目标 60°',
'抓紧把手','开门','保持','释放','撤臂','放手后保持','收臂','退车','最终停车','开启超时','整程通过',
'门角','机身纵向位移','夹爪中心与把手距离','双指接触','门净力','双指接触中','未同时接触','画面暂停在最后记录的位姿',
'达到 55 秒开启上限','新方案完成保持、释放和退车','两侧都计划后退 100 mm，转向逐步建立，再回到原航向。',
'注意航向变化。看似相近的姿态也会改变手臂可用的运动范围。','从门角和夹偏判断推进是否仍然顺畅。两侧使用相同的手臂控制规则。',
'右侧准备释放把手。左侧接近目标，但未能在规定时间内完成开启。','右转开启超时，左转完成整程。该方向在 92 号上未能通过。',
'仿真记录   /   6 倍速   /   相同抓持前缀   /   物理判据每 2 ms 检查   /   画面按 20 ms 姿态记录抽帧',
'随动','原站','对齐至首个开启样本','联动已完成','停止']
def atlas(fontpath):
    img=Image.new('L',(1250,len(strings)*38))
    for j,t in enumerate(strings):
        font=ImageFont.truetype(fontpath,22 if j in (0,1,2) or 24<=j<=28 else 17)
        ImageDraw.Draw(img).text((2,j*38+19),t,font=font,fill=255,anchor='lm')
    img.save(f'turn{scene}-text.png')
if sys.argv[1]=='labels':
    atlas(sys.argv[2])
    raise SystemExit
import pull90_video as v
maps=Image.open(Path(__file__).with_name(f'turn{scene}-text.png')).convert('L')
def put(im,j,x,y,c=v.WHITE,right=False):
    b=maps.crop((0,j*38,1250,(j+1)*38))
    b=b.crop((0,0,b.getbbox()[2],38))
    im.paste(c,(x-b.width if right else x,y-19,x if right else x+b.width,y+19),b)
def panel(board,draw,film,pose,j,tick,frozen):
    x=16+j*624; r=film.r
    c=v.COLORS[j]; passed=r['pass_strict']
    tone=(v.GOOD if passed else v.STOP) if frozen else c
    draw.rounded_rectangle((x,65,x+607,672),10,fill=v.PANEL)
    put(board,1+j,x+12,88,c)
    ph={'OPEN':5,'HOLD':6,'RELEASE':7,'RETREAT ARM':8,'POST RELEASE HOLD':9,'STOW':10,'RETREAT BASE':11,'FINAL':12}
    k=ph.get(pose['phase'],4)
    put(board,(14 if passed else 13) if frozen else k,x+595,88,tone,True)
    board.paste(pose['wide'],(x,111))
    if frozen:
        draw.rectangle((x,111,x+607,450),outline=tone,width=3)
        draw.rounded_rectangle((x+12,121,x+270,157),5,fill=v.BG)
        put(board,23 if not passed else 24,x+19,139,tone)
    put(board,15,x+12,473,v.MUTED)
    v.text(draw,x+74,473,'%5.2f°'%pose['angle'],24,c,True,True)
    draw.rounded_rectangle((x+180,468,x+515,478),4,fill=v.TRACK)
    draw.rectangle((x+180,468,x+180+int(335*min(1,max(0.,pose['angle']/60))),478),fill=c)
    v.text(draw,x+591,473,'60°',18,v.MUTED,True,right=True)
    board.paste(pose['detail'],(x+10,495))
    for l,(key,value) in enumerate([(16,'%+.1f mm'%pose['long_mm']),(17,'%.3f mm'%pose['gap']),(18,None),(19,'%.2f N'%pose['load'])]):
        y=508+36*l
        put(board,key,x+273,y,v.MUTED)
        if value:v.text(draw,x+592,y,value,20,c if l==0 else v.WHITE,True,True,right=True)
        else:put(board,20 if pose['both'] else 21,x+592,y,v.GOOD if pose['both'] else v.MUTED,True)
    if frozen:put(board,22,x+12,655,tone)
    else:v.text(draw,x+12,655,'T %+.2f s   /   M1 + Piper H   /   MuJoCo 3.3.0'%((pose['i']-film.zero)*.02),15,c,mono=True)
    if not frozen:
        from scipy.spatial.transform import Rotation
        def deg(i):
            return Rotation.from_quat(film.y[i,[5,6,7,4]]).as_euler('xyz',degrees=True)[2]
        delta=deg(pose['i'])-deg(film.zero)
        draw.rounded_rectangle((x+12,120,x+223,156),6,fill=v.BG)
        v.text(draw,x+20,138,'YAW   %+.2f deg'%delta,18,c,True,True)
    if not j:
        draw.rectangle((0,0,966,49),fill=v.BG)
        put(board,0,16,27)
        put(board,3,530,27,v.GOOD)
def frames(*a,**kw):
    for board,shot,last in baseframes(*a,**kw):
        yield board,shot,last
# Set the shared footer only after both sides have rendered.
baseframes=v.frames
def framepanel(board,draw,film,pose,j,tick,frozen):
    panel(board,draw,film,pose,j,tick,frozen)
    v.clock=tick*.02
    if j:
        v.end_open=film.r['open_steps']*.002
        v.end_run=film.duration
        if not frozen and pose['phase']=='OPEN':
            jaw=1000*(film.y[pose['i'],30]-film.y[pose['i'],31])
            v.text(draw,1216,655,'jaw %.2f mm'%jaw,16,v.GOOD,mono=True,right=True)
def labelled(*a,**kw):
    for b,shot,last in baseframes(*a,**kw):
        ImageDraw.Draw(b).rectangle((0,675,1263,733),fill=v.BG)
        t=v.clock
        put(b,25 if t<4.0 else 26 if t<22 else 27 if t<51.0 else 28 if t<55.03 else 29,16,691)
        put(b,30,16,719,v.MUTED)
        yield b,shot,last
v.frames=labelled
v.panel=framepanel
v.main()




