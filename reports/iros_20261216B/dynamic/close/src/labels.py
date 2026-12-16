"""Raster title strips only. Run on the host, then transfer labels.png with the script."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import os
lines=[
 '抓住把手后，机身与手臂一起开门、关门',
 '前拉   /   名义门 · 40 号   /   已知几何仿真   /   5 倍速',
 '实测门角','双指法向力','实测机身纵移','相对握稳起点，向前为正',
 '左指','右指','整机侧视','手端近景','同一握持状态分叉 · 门角随时间变化',
 '联动关门','驻车关门','直接放手','退离完成','夹偏越界','放手后停稳',
 '驶近','停稳','展开手臂','接近把手','闭爪握持','联动开门','开启保持',
 '联动关门','关闭保持','松爪','撤臂','脱手保持','收臂','机身退离','最终停车',
 '实测时间','分叉后时间','整程通过 · 关闭后无接触保持并退离','末态门角',
 '前拉打开后保持双指夹持，从同一物理状态比较三种动作。',
 '主动关门时，基座沿初始前向移动，手臂同步跟随门弧。',
 '驻车组夹偏越过 5 mm。直接放手后，门留在开启位置。',
 '联动组通过关门、保持、松爪、撤臂、收臂与退车停车。',
 '原记录为 500 Hz 物理仿真，画面从 50 Hz 姿态记录取样。',
 '开门','关门','换向','握持分叉','曲线在各自回合终止点截止。','门角','进入关闭区间','角度单位为度',
 '回弧机身前移','开启与关门期间双指持续承载','末段无接触，门角稳定','关门到位后继续保持，再松爪退离。']
if __name__=='__main__':
    sheet=Image.new('RGBA',(1040,48*len(lines)))
    d=ImageDraw.Draw(sheet)
    for i,t in enumerate(lines):
        n=30 if i==0 else 22 if i in (8,9,10,33,34) else 20 if 17<=i<=31 or 36<=i<=39 else 17
        f=ImageFont.truetype(os.environ.get('ZH_FONT',r'C:\Windows\Fonts\msyhbd.ttc'),n)
        d.text((1,24+i*48),t,font=f,anchor='lm',fill='white')
    sheet.save(Path(__file__).with_suffix('.png'))
