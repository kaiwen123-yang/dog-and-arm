from pathlib import Path as P
import json
src=P(__file__).parent
doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>M1 × Piper H ｜ 开门时，谁在带动夹爪？</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f3;color:#142f39;font:16px/1.6 "Microsoft YaHei",sans-serif}main{max-width:1160px;margin:auto;padding:32px}header,section{display:flex;justify-content:space-between;gap:16px;align-items:center}h1{font-size:32px;line-height:1.3;margin:6px 0 10px}small,.sub,footer{color:#526a74;font-size:14px}.brand{font:600 13px monospace;letter-spacing:2px;color:#007970}nav{display:flex;flex-wrap:wrap;gap:7px;margin:22px 0 16px}button{white-space:nowrap;cursor:pointer;font:inherit;font-size:14px;background:#fff;border:1px solid #ccd6d6;color:#344e5a;border-radius:7px;padding:8px 12px}button[aria-pressed=true]{background:#133b4d;border-color:#133b4d;color:#fff}button:hover{box-shadow:0 0 0 2px #50afaf}article{border:1px solid #dbe1de;border-radius:14px;background:white;padding:20px 24px}h2{margin:0;font-size:20px}#status{font-size:14px;font-weight:bold}#note{margin:6px 0 15px;font-size:15px}#nums,.charts{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}#nums{padding:14px 0;border-block:1px solid #e5ebe7;font-size:14px}.num{font:600 29px/1.5 Consolas,monospace;display:block}.charts{grid-template-columns:1fr 1fr;margin-top:14px;gap:24px}svg{display:block;width:100%;font:12px Arial;overflow:visible}#slide{min-width:0;width:100%;accent-color:#0c776f;margin:14px 0;cursor:ew-resize}#tick{min-width:140px;font:bold 17px Consolas;text-align:center}footer{margin:20px 0}label{font-size:14px}p{margin:6px 0}.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:14px}b{font-weight:600}.row{padding:14px;background:#eff6f5;border-radius:8px;margin-top:8px;font-size:14px}a{color:#006f78}
@media(max-width:760px){main{padding:16px}h1{font-size:24px}#nums{grid-template-columns:1fr 1fr}.charts{grid-template-columns:1fr}article{padding:15px}.num{font-size:21px}header{display:block}nav{gap:4px}button{padding:6px 8px}#tick{min-width:75px}}
</style>
<main>
<header><div><div class="brand">M1 × PIPER H　 /　 IROS　 /　 2026.12.15</div><h1>开门时，谁在带动夹爪？</h1></div><small>仿真记录　·　只显示抓稳后的开启段<br>累计位移沿把手运动的瞬时切线投影</small></header>
<nav id="list" aria-label="选择已有轨迹"></nav>
<article>
<section><h2 id="ttl"></h2><span id="status"></span></section>
<p id="note"></p><div id="nums"></div>
<div class="charts"><div><b>夹爪沿门弧的累计位移</b> <small>mm</small><div class="legend"><span style="color:#184470">━━ 夹爪合计</span><span style="color:#008a78">┅┅ 臂相对机身</span><span style="color:#b5491c">━━ 机身合计</span></div><svg id="all" viewBox="0 0 480 214"></svg></div>
<div><b>放大机身贡献</b> <small>mm · 纵轴独立</small><div class="legend"><span style="color:#b5491c">━━ 平移＋转动</span><span style="color:#6b659e">┅┅ 平移</span><span style="color:#617982">┅┅ 转动</span></div><svg id="zoom" viewBox="0 0 480 214"></svg></div></div>
<section><button id="start">起点</button><input type="range" aria-label="查看开启段的采样时刻" id="slide" min="0"><span id="tick"></span><button id="end">终点</button></section>
<div id="detail" class="row"></div>
</article>
<footer><p><b>读图方法</b>　两张图时间轴相同。机身贡献为负，说明该方向上手臂多走了一段。调姿仍可能改善关节余量、受力或握持。位移贡献不能直接解释成做功、成功原因或控制必要性。</p><p>从 20 ms 记录逐段计算，再抽取展示点。原始越界由 2 ms 裁判决定。数值取自已保存的关节位置和机身位姿，未补齐失败后的动作。不同编号、不同轮次的任务难度不同。</p><p id="source"></p></footer></main>
<script>
const data=__DATA__, keys=Object.keys(data.cases), $=id=>document.getElementById(id);
const meta=[
[3,'推 45','COORD-02 · 推 25° · 45 号受阻',1,'开门成功。手端推进约 319 mm，机身在该方向的累计贡献峰值约 0.60 mm。移除机身分配的对照也成功。'],
[4,'推 46','COORD-02 · 推 25° · 46 号受阻',1,'开门成功。去机身分配版本失败，简单机身调姿也能成功。这里值得研究姿态怎样影响夹持余量。'],
[5,'推 47','COORD-02 · 推 25° · 47 号反向助力',0,'仅臂 GA 通过。联合 GE 在开启时限内没有达到目标。轨迹按原始终止时刻截断。'],
[2,'推 40','COORD-02 · 推 25° · 40 号恒载',0,'曾推进后又被拉回，开启超时。整个回合没有进入释放，不能把本次失败归因于释放。'],
[1,'拉 91','COORD-02 · 拉 60° · 91 号无额外外载',1,'拉门迁移组唯一通过的起点与外载组合。额外机身调姿从未触发。'],
[0,'拉 90','COORD-02 · 拉 60° · 90 号受阻',0,'抓偏越界。首次越界发生在持续受阻和突然撤力分开之前。'],
[7,'D006 · 41','D006 · 拉 25° · 41 号高阻',1,'机身确实改变了位置。沿开门方向的净贡献为负，手臂补回了距离。不能据此判定身体动作无用。'],
[8,'D006 · 45','D006 · 拉 25° · 45 号高阻',0,'开启后在保持阶段越界。图只画开启阶段，整程仍为失败。注意和推门 45 号分属不同任务。'],
[6,'D005 · 16','D005 · 拉 15° · 16 号高阻',1,'基线超力，Refined 完成。开门时机身移动约 15 mm，沿门弧抵消一部分机械臂行程。']];
let points,which;
function graph(id,series,j){
 const el=$(id),tmax=points.at(-1)[0], vals=series.flatMap(s=>points.map(s[0]));
 let lo=Math.min(0,...vals),hi=Math.max(0,...vals),gap=Math.max(.02,hi-lo);lo-=.08*gap;hi+=.08*gap;
 const X=x=>52+x/tmax*410,Y=y=>182-(y-lo)/(hi-lo)*164;
 let bg='';
 for(let i=0;i<5;i++){let y=lo+i*(hi-lo)/4,x=i*tmax/4;bg+='<path d="M52 '+Y(y)+' H462" stroke="#e1e7e5"/><text x="44" y="'+(Y(y)+4)+'" fill="#49616e" text-anchor="end">'+y.toFixed(gap<5?2:1)+'</text><text x="'+X(x)+'" y="204" fill="#49616e" text-anchor="middle">'+x.toFixed(1)+'s</text>'}
 bg+='<path d="M52 '+Y(0)+' H462" stroke="#a3b7b3"/>';
 for(let [fn,c,d] of series)bg+='<polyline fill="none" stroke-width="2.3" stroke="'+c+'" stroke-dasharray="'+d+'" points="'+points.map(p=>X(p[0])+','+Y(fn(p))).join(' ')+'"/>';
 const line=X(points[j][0]);bg+='<path d="M'+line+' 10 V184" stroke="#152f36" stroke-dasharray="3 4"/>';
 for(let [fn,c] of series)bg+='<circle cx="'+line+'" cy="'+Y(fn(points[j]))+'" r="3.3" fill="'+c+'"/>';el.innerHTML=bg;
}
function update(){
 const j=+$('slide').value,p=points[j],base=q=>q[3]+q[4];
 $('nums').innerHTML=[['门角','°',p[1],'#173844'],['夹爪合计',' mm',p[6],'#184470'],['臂相对机身',' mm',p[5],'#008574'],['机身合计',' mm',base(p),'#b5491c']].map(([k,u,v,c])=>'<div>'+k+u+'<span class="num" style="color:'+c+'">'+v.toFixed(2)+'</span></div>').join('');
 $('tick').textContent=p[0].toFixed(2)+' s';
 graph('all',[[q=>q[6],'#184470','none'],[q=>q[5],'#008a78','6 5'],[base,'#b5491c','none']],j);
 graph('zoom',[[q=>q[3],'#6b659e','5 3'],[q=>q[4],'#617982','2 4'],[base,'#b5491c','none']],j);
 $('detail').textContent='此刻相对起点　·　机身水平位移 '+p[2].toFixed(3)+' mm　 /　滚转 '+p[8].toFixed(3)+'°　 /　俯仰 '+p[9].toFixed(3)+'°　 /　偏航 '+p[10].toFixed(3)+'°　 /　夹爪中心距把手 '+p[7].toFixed(3)+' mm';
}
function choose(i){
 let [key,short,title,ok,note]=meta[i];which=keys[key];points=data.cases[which];$('ttl').textContent=title;$('note').textContent=note;$('status').textContent=ok?'整程通过':'整程失败';$('status').style.color=ok?'#008574':'#b5491c';
 $('slide').max=points.length-1;$('slide').value=points.length-1;$('source').textContent='记录　'+which;
 [...$('list').children].forEach((b,k)=>b.setAttribute('aria-pressed',k===i));update();
}
meta.forEach((r,i)=>{let b=document.createElement('button');b.textContent=r[1];b.onclick=()=>choose(i);$('list').append(b)});
$('slide').oninput=update;$('start').onclick=()=>{$('slide').value=0;update()};$('end').onclick=()=>{$('slide').value=points.length-1;update()};choose(0);
</script></html>"""
(src/'motion.html').write_text(doc.replace('__DATA__',(src/'paths.json').read_text()),encoding='utf-8')

