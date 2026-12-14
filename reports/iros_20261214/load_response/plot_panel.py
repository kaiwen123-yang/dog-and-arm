"""Render a static outcome grid directly from D54 receipts with a plain SVG."""
from pathlib import Path
from xml.sax.saxutils import escape
import json
from scenarios import PROFILES, LAWS, design


def render(rows):
    assert len(rows)==128
    env=design()
    d={(r['env'],r['profile'],r['law']):r for r in rows}
    assert len(d)==128
    ink='#123049'; slate='#48647B';white='#fff'
    doc=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1210 760" width="1210" height="760" role="img" aria-labelledby="title desc">',
         '<title id="title">D54 的 128 项 P6 推门仿真</title>',
         '<desc id="desc">每行一个环境，右侧按外载和控制方案给出结果。下方为每方法通过数。</desc>',
         '<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei","PingFang SC",Arial,sans-serif;font-variant-numeric:tabular-nums}</style>']
    def rect(x,y,w,h,color,r=0):
        doc.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="{r}"/>')
    def t(x,y,s,size=15,color=ink,weight=400,anchor="start"):
        doc.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>')
    def center(x,y,s,*args):
        t(x,y,s,*args,anchor="middle")
    rect(0,0,1210,760,white)
    t(32,43,'推门 25°　|　同一初态下的外力方向与反馈对照',28,ink,700)
    t(32,77,'D54  ·  P6 特权工程控制  ·  8 个场景  ×  4 种外载  ×  4 种控制  ·  全部从起点运行',16,slate)
    labels=['无额外外力','阻力渐撤','阻力突撤','顺向助力']
    heads=['原','臂','身','双']
    for i,tag in enumerate(['场景','门质量','摩擦损失','外载幅值']):
        center([55,118,201,286][i],129,tag,15,slate,600)
        center([55,118,201,286][i],157,['分组','kg','N·m','N·m'][i],14,slate)
    for i,l in enumerate(labels):
        x=340+i*210
        rect(x,99,200,39,'#EAF0F6',7)
        center(x+100,125,l,17,ink,650)
        for j,name in enumerate(heads):
            center(x+25+j*50,160,name,15,slate,600)
    for i,e in enumerate(env):
        y=174+i*49+(12 if i>=4 else 0)
        rect(25,y,1156,44,'#F3F7FA' if i<4 else '#FAF6EF',5)
        for n,(x,s) in enumerate(zip([55,118,201,286],[f"{i:02d}",f"{12*e['mass_scale']:.2f}",f"{e['friction_Nm']:.2f}",f"{e['torque_Nm']:.2f}"])):
            center(x,y+29,s,16,ink,650 if n==0 else 400)
        for p,prof in enumerate(PROFILES):
            for j,m in enumerate(LAWS):
                a=d[i,prof,m]
                f=a['failure']or ''
                token,col=('✓','#00766B') if a['pass_p6'] else (
                    ('时','#975819') if f.startswith('timeout') else
                    ('距','#B53635') if f=='grip_base_or_handle_error' and a['tcp_mm']>5 else
                    ('力','#914B7E') if f=='door_force_limit' else ('其','#495A70'))
                x=340+p*210+j*50
                rect(x+4,y+5,42,34,col,4)
                center(x+25,y+29,token,18,white,600)
    t(36,616,'各列完成数',17,ink,600)
    for p,prof in enumerate(PROFILES):
        for j,m in enumerate(LAWS):
            total=sum(d[i,prof,m]["pass_p6"]for i in range(8))
            center(365+p*210+j*50,616,f"{total}/8",16,ink,700)
    t(32,654,'原　P6 原控制　　　臂　额外手臂反馈　　　身　额外机身调姿　　　双　两项同时开启',16,ink,500)
    t(32,687,'✓ 通过　　　时 超时　　　距 夹持距离越界　　　力 净力越界　　　其 其他原判失败',15,slate)
    t(32,721,'00–03 为常规随机化，04–07 为组合偏移。外载幅值只作用于后三组。结果用于开发，不能计入自主策略验收。',15,slate)
    doc.append('</svg>')
    return '\n'.join(doc)


if __name__=='__main__':
    p=Path(__file__).resolve().parent
    print(render(json.loads((p/'trials.json').read_bytes())))

