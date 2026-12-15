"""Create a standalone HTML file from measured traces and the paired audit."""
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
audit = json.loads((here/'paired_audit.json').read_bytes())
data = json.load(sys.stdin)
assert data['commit'] == audit['commit']
verified = 0
for runs in data['scenes'].values():
    for run in runs:
        a = audit['samples'].get(run['key'])
        if not a:
            assert run['group'] == 'earlyfixed'
            continue
        verified += 1
        assert run['ok'] == a['pass_full'] and run['end'] == a['final_deg']
        assert run['force'] == a['peak_open_N'] and round(1000*a['t_open']) == run['duration']
        if 'cross' in run:
            assert run['cross'] == [round(1000*a['t35']),round(1000*a['t40'])]
            run['middle_margin'] = a['arm_min_35_40_deg']
        if run['miss']:
            assert run['focus']['loss'] == [2*k for k in a['drop']['steps']]
assert verified == 13

html = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>门弧上的六个起点 · M1 与 Piper H</title>
<style>
:root{--ink:#132f39;--sub:#49646c;--line:#d9e4e6;--green:#00765d;--blue:#285fc1;--orange:#b0580d;--red:#be3d3c}
*{box-sizing:border-box}body{margin:0;background:#f2f6f6;color:var(--ink);font:15px/1.65 system-ui,"Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1310px;padding:22px 34px 35px;margin:auto}header,.between,.legend,.controls,.key{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.between{justify-content:space-between}header{padding-bottom:14px;border-bottom:1px solid #c2d4d6}header b{font-size:16px;letter-spacing:1px}
header span,.sub,footer,.how{font-size:13px;color:var(--sub)}h1,h2,p{margin:0}h1{font-size:clamp(21px,2.1vw,30px);line-height:1.4;margin:17px 0 5px}
h2{font-size:17px}small{font-size:12px;color:var(--sub)}.tag{font-size:12px;background:#e0eeeb;color:#176252;padding:3px 10px;border-radius:6px}
button{border:1px solid #c4d5d7;border-radius:9px;background:white;color:inherit;font:inherit;cursor:pointer}button:hover{border-color:#418f8b}
button:focus-visible,input:focus-visible,summary:focus-visible,.chart:focus-visible{outline:3px solid #35a68b;outline-offset:3px}
nav{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin:18px 0 0}nav button{padding:8px 4px;font-size:14px}nav button b{font-size:16px;margin-right:8px}
nav button[aria-pressed=true]{background:#143e46;color:white;border-color:#143e46}#caption{color:#37565d;max-width:1100px}
.charts{display:grid;grid-template-columns:minmax(0,1.22fr) minmax(0,1fr);gap:14px;margin:16px 0 14px}
section{background:white;border:1px solid var(--line);border-radius:13px;min-width:0;padding:17px 19px 15px;box-shadow:0 2px 6px #173e4a04}
.legend{font-size:13px;gap:5px 13px;min-height:26px;margin:3px 0 2px}.key{gap:6px}.key i{width:17px;border-top:3px solid var(--c);display:inline-block}
.chart{position:relative;width:100%;touch-action:pan-y;cursor:crosshair;user-select:none}.chart>svg{display:block;width:100%;height:247px;overflow:visible}
svg text{fill:var(--sub);font-size:12px}svg .strong{fill:var(--ink);font-weight:650}svg .off{display:none}
.tip{position:absolute;font-size:12px;line-height:1.7;color:white;background:#102f39f0;padding:7px 10px;border-radius:7px;pointer-events:none;box-shadow:0 2px 10px #102f3920;white-space:nowrap;z-index:1}
.controls{margin:3px 0 7px;gap:9px;min-height:28px}.controls input{min-width:0;flex:1;accent-color:var(--green);cursor:pointer}
.controls output{min-width:71px;text-align:right;font-weight:650;font-size:14px}.controls button{padding:2px 7px;font-size:12px}
.note{padding:9px 11px;border-radius:8px;background:#edf5f4;font-size:14px;line-height:1.6;min-height:61px}.note b{color:#006650}
.grid{margin:8px 0 10px}table{width:100%;border-collapse:collapse;text-align:right;font-size:14px}
th,td{padding:7px 8px;vertical-align:middle;border-top:1px solid #e6eded}th{font-weight:500;color:var(--sub);font-size:13px;background:#f6f9f9}
th:first-child,td:first-child{text-align:left}td small{display:block}td b{font-weight:650}.pass{color:#006751}.fail{color:var(--red)}
footer{margin-top:14px}details{border-top:1px solid #d2ddde;padding:8px 0;margin-top:8px}summary{cursor:pointer;color:#264a50;font-weight:600}details p{margin-top:5px}
code{font:12px/1.6 Consolas,monospace;overflow-wrap:anywhere}#ids{display:block;margin-top:5px}
@media(max-width:990px){main{padding:16px}nav{grid-template-columns:repeat(3,1fr)}.charts{grid-template-columns:1fr}.note{min-height:0}}
@media(max-width:780px){main{padding:12px}section{padding:13px 11px}header,.between{gap:3px}header b{font-size:15px}nav button{font-size:13px;padding:6px 0}
nav button b{font-size:15px;margin-right:4px}table,tbody,tr{display:block}thead{display:none}tr{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid var(--line);padding:9px 0;gap:6px}
td{display:block;text-align:left;border:0;padding:0 3px;font-size:13px}td:first-child{grid-column:1/-1}td:first-child small{display:inline;margin-left:8px}
td:not(:first-child):before{content:attr(data-title);display:block;color:var(--sub);font-size:11px}.chart>svg{height:218px}.key{gap:4px}.legend{gap:5px 8px}.sub{font-size:12px}}
@media(max-width:410px){nav button b{display:block}nav{gap:5px}.controls{gap:4px}.controls button{padding:2px 6px}}
</style></head>
<body><main>
<header><b>门弧上的六个起点</b><span>M1 × Piper H　/　60° 前拉　/　MuJoCo 仿真　/　2026.12.15</span></header>
<nav id="tabs" aria-label="选择拉门起点"></nav>
<div aria-live="polite"><h1 id="title"></h1><p id="caption"></p></div>
<div class="charts">
<section><div class="between"><h2>抓稳后，门转了多少</h2><span class="tag">实测门角 · °</span></div>
<div id="legend" class="legend"></div>
<div class="chart" id="chart" aria-label="从开启开始的门角轨迹"></div>
<div class="controls"><small>开启后</small><input id="time" type="range" aria-label="查看门角的时间"><output id="clock" for="time"></output></div>
<p class="note" id="explain"></p></section>
<section><div class="between"><h2 id="focusTitle"></h2><span class="tag" id="focusUnit"></span></div>
<div id="focusLegend" class="legend"></div><div class="chart" id="focus"></div>
<div class="controls"><small>开启后</small><input id="detail" type="range" aria-label="查看局部信号的时间"><output id="detailClock" for="detail"></output><button id="jump"></button></div>
<p class="note" id="focusNote"></p></section></div>
<section><div class="between"><h2>同一抓稳起点的整程判定</h2><span class="sub">通过要求完成 13 个阶段，含保持、释放、退出和停车</span></div>
<div class="grid"><table><thead><tr id="heads"></tr></thead><tbody id="rows"></tbody></table></div>
<p id="caution" class="sub"></p></section>
<footer>
<p>悬停、点按或拖动时间轴查看读数。主图每 100 ms 取一帧，并补入关键时刻和开启末样本。圆点表示最后一次采样，失败后不延长曲线。各区段时刻与峰值由 2 ms 原始记录计算。</p>
<details><summary>核查版本、采样率和可比范围</summary>
<p>共 14 条固定控制回放。每组已核对初始状态、抓稳前的状态与命令摘要、开启步号、环境及干预参数。全程时间从驶近开始，失败记录截至原判终止。开启曲线显示 OPEN 阶段，表内终角为整程最后门角，因此两者可能略有不同。机身纵移按开启期间首末两帧在起始航向上的投影计算，姿态记录 50 Hz，负值表示后退。</p>
<p>净力为门对机器人的三维合力模长。第 1、2 指分列的是接触法向载荷，不能直接相加来还原净力。缺载统计任一指未超过 0.01 N 的开启子步，原失握判决另有持续时间要求。时间轴数值取最近的展示样本。局部图另标采样步长。</p>
<p>已知门几何与仿真状态，额外主动外载为零。六个起点按机理选取，包含开发、确认与回归记录。不能从这一页估计总体成功率。分段结果是事后分析，需用新样本验证。</p>
<p>原始证据提交 <code id="commit"></code>，目录 <code>reports/iros_20261215/{pull90,high}/index.json</code>。当前显示的运行标识如下。</p>
<code id="ids"></code></details></footer>
</main>
<script>
'use strict';
const DATA=__DATA__, $=id=>document.getElementById(id);
const C={park:'#285fc1',move:'#00765d',sync:'#b0580d',risk:'#bd3547',gray:'#667886'};
const roles={armcontrol:'park',armhigh:'park',final:'move',frozenhigh:'move',revise40:'sync',earlyfixed:'move',check40:'sync',simultaneous:'move',coordinated:'sync'};
const names={park:'同臂驻车',move:'联动',sync:'联动减载'};
const tabs=[[208,'中段迟滞'],[210,'中段复核'],[403,'夹偏越界'],[411,'末段超时'],[93,'瞬时卸载'],[510,'接触退化']];
const fmt=(x,n=3)=>Number(x).toFixed(n),sec=x=>fmt(x/1000),ms=x=>x/1000;
const col=r=>C[roles[r.group]], lab=r=>names[roles[r.group]];
const range=(n,start,step)=>Array.from({length:n},(_,i)=>start+i*step);
const key=(c,s)=>'<span class="key"><i style="--c:'+c+'"></i>'+s+'</span>';
const axes=(n,step)=>Array.from({length:Math.floor(n/step)+1},(_,i)=>i*step);
const heading=['控制版本','整程结果','终角 °','开启 s','整程 s','纵移 mm','净力峰 N','夹偏峰 mm','缺载步数'];
$('heads').innerHTML=heading.map(t=>'<th>'+t+'</th>').join('');
$('commit').textContent=DATA.commit;
let selected=208;
function trace(r,tail=false){
 const t0=tail?46000:0, step=tail?50:100, ys=(tail?r.tail:r.sample).map(ms), xs=range(ys.length,t0,step);
 if(xs.at(-1)!==r.duration-2){xs.push(r.duration-2);ys.push(ms(r.last));}
 for(const [t,v] of r.exact){
  if(t<t0||xs.includes(t))continue;
  const i=xs.findIndex(x=>x>t);
  if(i>=0){xs.splice(i,0,t);ys.splice(i,0,ms(v));}
 }
 return {xs,ys,label:lab(r),color:col(r),group:r.group};
}
function nearest(xs,v){
 let l=0,h=xs.length-1;while(l<h){let m=(l+h)>>1;if(xs[m]<v)l=m+1;else h=m;}
 return l>0&&v-xs[l-1]<xs[l]-v?l-1:l;
}
function plot(id,spec){
 const box=$(id),main=id==='chart', slider=$(main?'time':'detail'), clock=$(main?'clock':'detailClock');
 const W=Math.floor(box.clientWidth),H=window.innerWidth<=780?218:247;
 const L=40,R=W-12,T=19,B=H-34, w=R-L, h=B-T;
 const {x0,x1,y0,y1,lines,unit}=spec, X=v=>L+w*(v-x0)/(x1-x0),Y=v=>B-h*(v-y0)/(y1-y0);
 const text=(x,y,t,a='middle',cls='')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'" class="'+cls+'">'+t+'</text>';
 const line=(x,y,x2,y2,c='#dbe6e6',extra='')=>'<line x1="'+x+'" x2="'+x2+'" y1="'+y+'" y2="'+y2+'" stroke="'+c+'" '+extra+'/>';
 let s='<svg aria-hidden="true" viewBox="0 0 '+W+' '+H+'">';
 if(spec.band){const [a,b]=spec.band;s+='<rect x="'+L+'" y="'+Y(b)+'" width="'+w+'" height="'+(Y(a)-Y(b))+'" fill="#ebf1db"/>';}
 for(const v of spec.yticks)s+=line(L,Y(v),R,Y(v))+text(L-7,Y(v)+4,v,'end');
 for(const [i,v] of spec.xticks.entries()){
  if(i&&i<spec.xticks.length-1&&X(v)-X(spec.xticks[i-1])<30)continue;
  s+=line(X(v),B,X(v),B+4,'#b0c6c7')+text(X(v),B+18,String(Number((v/1000).toFixed(3))),X(v)>R-13?'end':'middle');
 }
 if(spec.rule){let [v,t]=spec.rule;s+=line(L,Y(v),R,Y(v),C.risk,'stroke-dasharray="4 4"')+text(L+4,Y(v)-6,t,'start','strong');}
 if(spec.mark!=null){const x=X(spec.mark);s+=line(x,T,x,B,C.risk,'stroke-dasharray="3 4"');}
 s+='<defs><clipPath id="clip'+id+'"><rect x="'+L+'" y="'+T+'" width="'+w+'" height="'+h+'"/></clipPath></defs>';
 for(const a of lines){
  const pts=a.xs.map((x,i)=>fmt(X(x),2)+','+fmt(Y(a.ys[i]),2)).join(' ');
  s+='<polyline points="'+pts+'" fill="none" stroke="'+a.color+'" stroke-width="'+(spec.bold?6:2.1)+'" stroke-linejoin="round" stroke-linecap="round" clip-path="url(#clip'+id+')"/>';
  if(main||spec.bold){s+='<circle cx="'+X(a.xs.at(-1))+'" cy="'+Y(a.ys.at(-1))+'" r="3.3" fill="'+a.color+'"/>';}
  if(spec.bold){s+=text(X(a.xs[0])+1,Y(a.ys[0])-12,sec(a.xs.at(-1)-a.xs[0])+' s','start','strong');}
 }
 for(const t of spec.loss||[]){
  const ix=nearest(lines[0].xs,t);
  s+='<circle cx="'+X(t)+'" cy="'+Y(0)+'" r="4" fill="'+C.risk+'"/><circle cx="'+X(t)+'" cy="'+Y(lines[0].ys[ix])+'" r="4" fill="#fff" stroke="'+C.risk+'" stroke-width="2"/>';
 }
 s+='<g id="cursor'+id+'">'+line(0,T,0,B,'#102c37','stroke-dasharray="4 3"')+'</g></svg><div hidden class="tip"></div>';
 box.innerHTML=s;
 const cur=$('cursor'+id),tip=box.querySelector('.tip');
 const times=lines.flatMap(a=>a.xs);
 if(spec.bold)times.push(...range((x1-x0)/100+1,x0,100));
 const timeline=[...new Set(times)].sort((a,b)=>a-b);
 slider.min=0;slider.max=timeline.length-1;slider.step=1;
 function seek(t,show){
  const idx=nearest(timeline,t),at=timeline[idx],px=X(at);
  slider.value=idx;clock.textContent=sec(at)+' s';slider.setAttribute('aria-valuetext',sec(at)+' 秒');
  cur.setAttribute('transform','translate('+px+' 0)');
  const vals=lines.map(a=>{
   const i=nearest(a.xs,at), active=at>=a.xs[0]&&at<=a.xs.at(-1);
   const value=spec.bold?(active?'区段内':at<a.xs[0]?'尚未到达':'已通过'):(active?fmt(a.ys[i])+unit:'已结束');
   return a.label+'　'+value;
  });
  tip.innerHTML='<b>'+sec(at)+' s</b><br>'+vals.join('<br>');
  tip.hidden=!show;tip.style.top='10px';tip.style.left=Math.max(0,Math.min(W-tip.offsetWidth,px+10+tip.offsetWidth>W?px-tip.offsetWidth-9:px+10))+'px';
 }
 function pointer(e){const p=e.clientX-box.getBoundingClientRect().left;seek(x0+Math.max(0,Math.min(1,(p-L)/w))*(x1-x0),true);}
 box.onpointermove=pointer;box.onpointerdown=pointer;box.onpointerleave=e=>{if(e.pointerType!=='touch')tip.hidden=true;};
 slider.oninput=()=>seek(timeline[Number(slider.value)],true);slider.onblur=()=>tip.hidden=true;
 if(!main)$('jump').onclick=()=>seek(spec.at,true);
 seek(spec.at,false);
}
function draw(){
 const n=selected,rs=DATA.scenes[n],A=rs[0],B=rs[1],Z=rs.at(-1),mid=n===208||n===210,late=n===411,slip=n===403;
 const contact=!mid&&!late&&!slip;
 for(const a of $('tabs').children)a.setAttribute('aria-pressed',String(+a.dataset.id===n));
 $('legend').innerHTML=rs.map(r=>key(col(r),lab(r))).join('');
 let fd, focusTitle,focusUnit,mainNote,focusNote,cap,title,highlight;
 if(mid){
  const span=r=>sec(r.cross[1]-r.cross[0]);
  title='同样的手臂控制，联动更快走过 35°–40°';
  cap='同一握持起点改变轮动和腿姿。驻车耗时 '+span(A)+' 秒才走过这 5°，联动只用 '+span(B)+' 秒。';
  highlight=A.cross[0];
  mainNote='驻车在 '+fmt(A.end,2)+'° 超时。联动后退 '+fmt(-B.travel_mm,2)+' mm，开启用时 '+sec(B.duration)+' s，随后完成保持和退离。';
  focusTitle='首次到达 35° 至 40°';focusUnit='时间区间 · s';
  focusNote='该段驻车臂关节余量仍有 <b>'+fmt(A.middle_margin,2)+'°</b>，联动为 '+fmt(B.middle_margin,2)+'°。驻车迟滞不能单靠关节触限解释。';
  const lines=rs.map((r,i)=>({label:lab(r),color:col(r),xs:r.cross,ys:[2-i,2-i]}));
  fd={x0:8000,x1:48000,y0:.3,y1:2.8,yticks:[],xticks:[10000,20000,30000,40000,48000],lines,unit:'s',bold:true,at:A.cross[0]};
  $('jump').textContent='驻车入段';
 }else if(slip){
  title='双指仍然承载，夹偏先越过了 5 mm';
  cap='驻车、联动和减载联动都在约 33° 失败。减载候选用完 16 次回正后，轴向退出量继续增长。';
  const f=Z.focus;highlight=f.last;mainNote='三条曲线均按夹偏越界终止。当前候选停在 '+fmt(Z.end)+'°，开启时没有任何一个子步缺失双指载荷。';
  focusTitle='减载联动的末次回正';focusUnit='位移 · mm　/　10 ms';
  const lines=['总夹偏','轴向退出','回正指令'].map((s,i)=>({label:s,color:[C.risk,C.sync,C.park][i],xs:f.ms,ys:f.values[i].map(ms)}));
  fd={x0:27000,x1:f.ms.at(-1),y0:0,y1:5.5,yticks:[0,1,2,3,4,5],xticks:[27000,28000,29000,29808],lines,unit:' mm',rule:[5,'夹偏上限 5 mm'],mark:f.last,at:f.last};
  focusNote='竖线为 '+sec(f.last)+' s，末次回正指令归零。末样本轴向退出 <b>'+fmt(lines[1].ys.at(-1))+' mm</b>，两指仍有 '+f.fingers.map(v=>fmt(v/1000,2)).join(' / ')+' N。';
  $('jump').textContent='回正归零';
 }else if(late){
  title='联动先到 58°，随后未能满足终点条件';
  cap='提前平滑版联动比同臂驻车早 '+sec(A.reach[0]-B.reach[0])+' 秒到 58°。只有驻车在时限内满足了完整的开启判据。';
  highlight=B.reach[0];mainNote='驻车 '+sec(A.reach[1])+' s 达到 59.55°，'+sec(A.duration)+' s 完成开启。联动、减载联动分别在 '+fmt(B.end)+'° 和 '+fmt(Z.end)+'° 超时。';
  focusTitle='放大最后 9 秒';focusUnit='门角 · °　/　50 ms';
  fd={x0:46000,x1:55000,y0:57.4,y1:60.1,yticks:[57.5,58,58.5,59,59.5,60],xticks:[46000,48000,50000,52000,55000],lines:rs.map(r=>trace(r,true)),unit:'°',rule:[59.55,'59.55° 必要门槛'],at:A.reach[1]};
  focusNote='进入 ±2° 容差带后，有效角仍须达到 59.95°。前视最多 0.40°，实测角至少要到过 <b>59.55°</b>，并满足连续 0.15 s 的全部条件。';
  $('jump').textContent='到达门槛';
 }else{
  const f=Z.focus;highlight=f.peak;
  title='门开完了，第 1 指却在约 '+fmt(f.angle,1)+'° 短暂卸载';
  cap='两条轨迹均为联动，只改变回正时的侧向牵引参考。原方案保持双指载荷，减载候选出现 '+Z.miss+' 个彼此分隔的 2 ms 缺载样本。';
  mainNote='两版都完成 13 个阶段。候选的开启净力峰升至 <b>'+fmt(Z.force)+' N</b>。主图看不清 2 ms 的瞬时事件，局部图保留每个物理步。';
  focusTitle='减载联动的接触峰';focusUnit='载荷 · N　/　2 ms';
  const lines=['门净力','第 1 指','第 2 指'].map((s,i)=>({label:s,color:[C.sync,C.park,C.move][i],xs:f.ms,ys:f.values[i].map(ms)}));
  fd={x0:f.ms[0],x1:f.ms.at(-1),y0:0,y1:6,yticks:[0,2,4,6],xticks:[0,.333,.667,1].map(p=>f.ms[Math.round(p*(f.ms.length-1))]),lines,unit:' N',loss:f.loss,at:f.peak};
  focusNote='红点为第 1 指卸载，发生在 <b>'+f.loss.map(sec).join('、')+' s</b>。红圈为同时刻净力。'+sec(f.peak)+' s 恰为开启净力峰。';
  $('jump').textContent='定位力峰';
 }
 $('title').textContent=n+' 号　'+title;$('caption').textContent=cap;
 $('focusTitle').textContent=focusTitle;$('focusUnit').textContent=focusUnit;
 $('focusLegend').innerHTML=fd.lines.map(a=>key(a.color,a.label)).join('');
 $('explain').innerHTML=mainNote;$('focusNote').innerHTML=focusNote;
 $('focus').setAttribute('aria-label',focusTitle);
 plot('chart',{x0:0,x1:slip?32000:56000,y0:0,y1:slip?36:62,lines:rs.map(r=>trace(r)),yticks:slip?[0,10,20,30]:[0,15,30,45,60],xticks:axes(slip?30000:50000,slip?5000:10000),unit:'°',at:highlight,band:mid?[35,40]:late?[58,59.55]:contact?[36.4,39]:null});
 plot('focus',fd);
 $('rows').innerHTML=rs.map(r=>{
  const end=r.ok?'通过':r.fail==='timeout:open'?'开启超时':'夹偏越界';
  const row=['<b style="color:'+col(r)+'">'+lab(r)+'</b><small>'+r.group+'</small>','<b class="'+(r.ok?'pass':'fail')+'">'+end+'</b>',fmt(r.end),sec(r.duration),sec(r.total),fmt(r.travel_mm,2),fmt(r.force),fmt(r.gap),r.miss?'<b class="fail">'+r.miss+'</b>':'0'];
  return '<tr>'+row.map((v,i)=>'<td data-title="'+heading[i]+'">'+v+'</td>').join('')+'</tr>';
 }).join('');
 $('caution').textContent=mid?'同臂驻车为事后补充的强对照。两组控制器分别读取自身反馈，比较的是轮动、站位参考和腿姿共同改变后的整套效果。':contact?'两版均有轮动与腿姿。只在回正重叠时把附加侧向参考最多减小 40%，实际力由接触产生。'+(n===510?'该例是 501–512 中唯一由连续承载转为缺载的起点。':'该例属于已见条件的回归复验。'):'蓝线与绿线比较同手臂下的驻车和联动。绿线与橙线比较同联动下的减载效果。橙线尚无同配方驻车对照。';
 $('ids').innerHTML=rs.map(r=>r.key).join('<br>');
}
for(const [id,s] of tabs){
 const button=document.createElement('button');button.dataset.id=id;button.innerHTML='<b>'+id+'</b>'+s;
 button.onclick=()=>{selected=id;draw()};$('tabs').append(button);
}
draw();let refresh;window.addEventListener('resize',()=>{clearTimeout(refresh);refresh=setTimeout(draw,100)});
</script></body></html>"""
page = html.replace('__DATA__',json.dumps(data,ensure_ascii=True,separators=(',',':'),allow_nan=False))
(here/'motion_review.html').write_text(page,encoding='utf-8')
