"""Build the portable trial comparison from frozen_curve.json. No external code or network access."""
from pathlib import Path
import json
here=Path(__file__).resolve().parent
data=json.loads((here/'frozen_curve.json').read_bytes())
for key,g in data['groups'].items():
    assert len(g['series'])>=12 and len({r['root']for r in g['series'].values()})==1
    for s in g['series'].values():
        assert all(len(r)==len(data['columns'])for r in s['points'])
template="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>高阻拉门 · 受力和姿态对照</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
:root{--ink:#122e3b;--p:#006e66;--q:#b54c1b;--paper:#fffefa;--gray:#4a626c;--border:#d9e3e5}
body{margin:0;color:var(--ink);background:#eef3f3;font:15px/1.55 "Microsoft YaHei UI","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1240px,94vw);margin:0 auto;padding:24px 0 34px}
header,.bar,.line,.flex{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
header{margin-bottom:14px}h1{font-size:clamp(21px,2.1vw,31px);margin:0}h2{font-size:18px;margin:2px 0}small,footer{font-size:13px;color:var(--gray)}
p{margin:5px 0}button,select{background:white;border:1px solid #bbccce;color:var(--ink);font:inherit;padding:5px 10px;border-radius:6px;cursor:pointer}
button:hover,select:hover{border-color:var(--p)}button[aria-pressed=true],button.primary{background:var(--ink);color:white;border-color:var(--ink)}
#overview{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:12px}
article,.board,.note,details{background:var(--paper);border-radius:10px;padding:14px 19px;border:1px solid var(--border)}
article{border-left:5px solid var(--accent)}article strong,article h2{color:var(--accent)}.stats{display:grid;grid-template-columns:1.18fr 1fr 1fr;gap:8px;margin-top:7px}
.stats strong{font-size:23px;font-weight:650;display:block;line-height:1.3}.stats small{display:block}
#line{margin:8px 0}#counter{font:600 20px Consolas,monospace}.p{color:var(--p)}.q{color:var(--q)}.line{gap:6px}
.bar{margin-bottom:8px}.flex{justify-content:flex-start;gap:6px}.board{padding:14px 20px 12px}
#plots{display:grid;grid-template-columns:1fr 1fr;gap:4px 22px}figure{margin:0;min-width:0;padding-top:8px;border-top:1px solid #e5eaeb}
svg{width:100%;display:block;cursor:crosshair;overflow:visible}svg text{font:12px "Microsoft YaHei",sans-serif;fill:#526c75}
input{accent-color:var(--p);width:100%;cursor:ew-resize;margin:7px 0}figcaption{font-weight:600;display:flex;justify-content:space-between;align-items:baseline;gap:5px;flex-wrap:wrap}
figcaption span{font-size:14px}#pickers{gap:10px}#var{max-width:92vw}#tag{color:#7c3330}
.note{margin-top:12px}#explain{line-height:1.75}details{margin-top:10px}summary{cursor:pointer;font-weight:bold}footer{padding:12px 4px 0}
@media(max-width:800px){main{padding-top:14px}#plots{grid-template-columns:1fr}.board,article,.note{padding:12px}article h2{font-size:16px}#overview{grid-template-columns:1fr;gap:8px}.stats strong{font-size:19px}button,select{font-size:14px}.stats{gap:3px}.line svg text{font-size:16px}figcaption span{font-size:13px}}
</style></head>
<body><main>
<header><div><small>M1 ＋ Piper H　/　D006　/　MuJoCo　/　3.2 N·m</small><h1>拉开 25° 的门，机身帮了多少？</h1></div>
<div class="flex" id="pickers"><div class="flex" id="roots"><button id="r03">03</button><button id="r06">06</button><button id="r41">41</button><button id="r45">45</button></div><select aria-label="选择对照方法" id="var"></select></div></header>
<section id="overview"></section>
<section class="board">
<div class="bar"><div class="flex"><button id="play" class="primary">慢放</button><output id="counter"></output><small>仿真时间</small></div><div class="flex" id="marks"></div></div>
<input type="range" min="0" step="1" id="seek" aria-label="每次移动一个控制周期">
<div class="bar" id="line"><small>绿线为组合方法，橙色虚线为所选对照。点击曲线或用方向键，每步 20 ms。</small><small id="tag"></small></div>
<div id="plots"></div>
</section>
<section class="note"><h2 id="finding"></h2><p id="explain"></p><p><small id="foot"></small></p></section>
<details><summary>怎样读这些数据</summary>
<p>每组从最初时刻独立运行。图中只展示抓握到保持结束或失败的区间。每条线到原始记录结束处截止，不对失败侧补帧。两条记录对齐绝对仿真时间。</p>
<p>力和距离曲线取一个控制周期内最多十个 2 ms 子步的峰值，开门角取区间末值。命令和关节量取周期开始的记录。裁判只在对应阶段应用限制，顶栏显示原生开门与保持阶段的统计。刚进入或离开阶段的周期可以跨越阶段边界。</p>
<p>机身高度和俯仰以各自转门参考开始时为零点。切向偏差为手相对把手沿开门方向的投影。位移估计是根据以前各周期的受力估计累积的变化量，不能与 5 mm 的绝对距离相比较。灰色竖线是当前时间。图中的 23° 是最低角度，还需要稳定保持、松手、退离与最终停车。</p></details>
<footer>仅仿真开发。03、06 是开发起点，41、45 是冻结后的新起点。顶部为全程最大门角和带载阶段峰值，图中仅展示握合后段至保持结束。数据文件为 review/frozen_curve.json。</footer>
</main><script>
const data=__DATA__,get=id=>document.getElementById(id), pick=get('var'),seek=get('seek');
const names={no_leg:'去掉主动腿姿',refined:'上轮 D005',arm:'只让手臂调整',no_wheel:'去掉新增轮速',fixed:'按时钟调姿态',tx9:'全程用 Transformer',conv:'只用卷积估力',time:'按时间代替累计量',zeroD:'取消累计调节',analytic:'全程用解析估力',clock:'按时钟动作',no_pre_v:'去掉抓前轮速',no_loaded_v:'去掉带载轮速',no_pre_pose:'去掉抓前腿姿',no_loaded_pose:'去掉带载腿姿'};
const explanations={no_leg:'关掉额外的升降和俯仰参考，四条腿仍保留正常的支撑与稳定控制。',refined:'同一扇高阻门，上轮的高阻拉门调整没有及时生效。新方法改变了起动、腕姿、受力分配和卸力过程。',arm:'同时去掉新增的车轮请求和主动腿姿，保留原有稳定控制。',no_wheel:'仅取消新增的轮速和转向请求。原有驻车控制照常工作。',fixed:'按预先设定的时间安排机身高度和俯仰，手臂仍保留估力调节。',tx9:'把起动和累计受力全部交给 9 帧 Transformer。估力变动会改变起动时的动作。',conv:'把累计偏移的输入也换回 5 帧卷积，其他动作逻辑保持一致。',time:'原有起动仍由估力决定，后段用时间代替累计受力信号。',no_pre_v:'抓住把手前只去掉微调的轮速，保持同一时间窗和腿姿。',no_loaded_v:'抓住把手以后去掉独立轮速请求。',no_pre_pose:'抓住把手前去掉额外机身升降和俯仰。',no_loaded_pose:'只去掉带载期间的主动姿态。',analytic:'用物理估计器同时提供起动和累计项。',clock:'以时间控制替代起动和受力累计反馈。',zeroD:'取消累计调节引发的额外加速和握紧，其余估力与姿态逻辑保留。'};
for(let k in names)pick.add(new Option(names[k],k));
let key='06',L,R,timer,lo,hi,range,graphs=[];
const fmt=(v,n=2)=>v==null?'—':Number(v).toFixed(n);
function summary(s,title,color){let [angle,f,x]=s.results;return '<article style="--accent:'+color+'"><div class="line"><h2>'+title+'</h2><strong>'+(s.full?'12 步完成':s.events+'/12　'+(s.cause.includes('TCP')?'位置超限':'力超限'))+'</strong></div><div class="stats">'+[['最大门角',fmt(angle)+'°'],['峰值反力',fmt(f,3)+' N'],['最大距离',fmt(x,3)+' mm']].map(([l,x])=>'<div><small>'+l+'</small><strong>'+x+'</strong></div>').join('')+'</div></article>'}
const list=[[1,'门角 / °',0,27,23],[3,'手与把手距离 / mm',0,5.5,5],[2,'门的合力 / N',0,6.6,6],[4,'沿开门方向的偏差 / mm',-5.5,5.5,0],[12,'机身高度变化 / mm',-2.5,1,0],[13,'机身俯仰变化 / mrad',-1,2.5,0],[8,'累计受力推算的位移 / mm',-1,10,null],[17,'末段卸力参考 / mm',0,9,null]];
function plot([col,title,lower,upper,targ]){
 let w=560,h=113,l=36,r=546,d=89,uy=10;
 const X=s=>l+(r-l)*(s-lo)/(hi-lo),Y=y=>d-(d-uy)*(y-lower)/(upper-lower);
 let box=document.createElement('figure');let y='';let label=(x,v,z,extra='')=>'<text x="'+x+'" y="'+v+'" '+extra+'>'+z+'</text>';
 let ln=(x,b,x2,c,color,attrs='')=>'<line x1="'+x+'" y1="'+b+'" x2="'+x2+'" y2="'+c+'" stroke="'+color+'" '+attrs+'/>';
 for(let v of [lower,(lower+upper)/2,upper])y+=ln(l,Y(v),r,Y(v),'#dce5e7')+label(l-6,Y(v)+4,+fmt(v,2),'text-anchor="end"');
 for(let t=Math.ceil(lo);t<=Math.floor(hi);t++)y+=ln(X(t),uy,X(t),d,'#e8eded')+label(X(t),106,t+'s','text-anchor="middle"');
 if(targ!==null)y+=ln(l,Y(targ),r,Y(targ),targ?'#a35950':'#96acb6','stroke-dasharray="3 4"')+(targ?label(l+5,Y(targ)-3,targ):'');
 function path(s,c,a){let v=s.points.filter(p=>p[col]!=null);if(!v.length)return '';return '<path fill="none" stroke="'+c+'" stroke-width="2.2" '+a+' d="'+v.map((p,i)=>(i?'L':'M')+fmt(X(p[0]))+','+fmt(Y(p[col]))).join('')+'"/>'}
 y+=path(L,'#006e66','')+path(R,'#b54c1b','stroke-dasharray="6 3"');
 y+=ln(0,uy,0,d,'#314755','class="marker"');
 box.innerHTML='<figcaption>'+title+'<span></span></figcaption><svg viewBox="0 0 '+w+' '+h+'" aria-label="'+title+'">'+y+'</svg>';
 get('plots').append(box);
 let svg=box.querySelector('svg');svg.onclick=e=>{let b=svg.getBoundingClientRect();goto(Math.round(((e.clientX-b.left)*w/b.width-l)/(r-l)*range))};
 graphs.push([box.querySelector('span'),box.querySelector('.marker'),col,X]);
}
function sample(s,t){if(t<s.points[0][0]-.001||t>s.points.at(-1)[0]+.001)return null;return s.points.find(p=>p[0]>=t-.001)}
function show(){
 let t=Math.min(hi,lo+Number(seek.value)*.02),a=sample(L,t),b=sample(R,t);
 get('counter').textContent=fmt(t,3)+' s';get('tag').textContent=(!a?'组合不在显示区间　':'')+(!b?'对照不在显示区间':'');
 for(let [el,m,c,X] of graphs){
  m.setAttribute('x1',X(t));m.setAttribute('x2',X(t));
  el.innerHTML='<span class="p">'+fmt(a?.[c],3)+'</span>　<span class="q">'+fmt(b?.[c],3)+'</span>';
 }
}
function stop(){clearInterval(timer);timer=null;get('play').textContent='慢放'}
function goto(i){stop();seek.value=Math.max(0,Math.min(range,i));show()}
function render(){
 let obj=data.groups[key],sel=pick.value;
 if(!obj.series[sel])sel='no_leg';
 pick.innerHTML='';
 for(let k in names)if(obj.series[k])pick.add(new Option(names[k],k));
 pick.value=sel;
 for(let v in data.groups)get('r'+v).setAttribute('aria-pressed',String(key===v));
 L=obj.series.hybrid;R=obj.series[sel];
 lo=Math.min(L.points[0][0],R.points[0][0]);hi=Math.max(L.points.at(-1)[0],R.points.at(-1)[0]);range=seek.max=Math.ceil((hi-lo)*50-1e-8);
 
 get('overview').innerHTML=summary(L,'卷积起动 ＋ Transformer 累计','var(--p)')+summary(R,names[sel],'var(--q)');
 let cut=obj.pairs[sel].prefix_steps*.002;
 get('foot').textContent='前 '+fmt(cut,3)+' s 的原生物理记录相同。'+(R.early_ms?'对照提前 '+R.early_ms+' ms 伸臂。':'两者都无提前许可。');
 get('finding').textContent=key+' 号　'+(!L.full?'两种方法都未完成，保留失败。':R.full?'两种方法都完成了整程。':'同一个起点，只有组合方案完成整程。');
 get('explain').textContent=explanations[sel]+(key==='45'?' 第 210 拍开始卸力，84 ms 后位置越界。':(' 第 210 拍开始卸力，'+fmt(L.times[5],3)+' s 完成保持，'+fmt(L.times[11],3)+' s 完成停车。'));
 get('plots').innerHTML='';graphs=[];list.forEach(plot);
 let marks=get('marks');marks.innerHTML='';
 for(let [l,t] of [['起动',L.start_tick*.02],['身体介入',(L.start_tick+32)*.02],['累计调节',(L.start_tick+92)*.02],['卸力开始',(L.start_tick+210)*.02],['对照末拍',R.points.at(-1)[0]],['本组末拍',hi]]){
  let b=document.createElement('button');b.textContent=l;b.onclick=()=>goto(Math.max(0,Math.floor((t-lo)*50+.0001)));marks.append(b)
 }
 goto(Math.floor((Math.min(L.points.at(-1)[0],R.points.at(-1)[0])-lo)*50))
}
for(let k in data.groups)get('r'+k).onclick=()=>{key=k;render()};pick.onchange=render;
seek.oninput=()=>{stop();show()};get('play').onclick=()=>{if(timer){stop();return}if(+seek.value>=range)seek.value=0;get('play').textContent='暂停';timer=setInterval(()=>{seek.value=+seek.value+1;show();if(+seek.value>=range)stop()},80)};
document.onkeydown=e=>{if(e.target===pick||e.target===seek)return;if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();goto(+seek.value+(e.key==='ArrowLeft'?-1:1))}};
render();
</script></body></html>"""
(here.parent/'四起点逐拍复核.html').write_text(template.replace('__DATA__',json.dumps(data,separators=(',',':'),ensure_ascii=False)),encoding='utf-8')
