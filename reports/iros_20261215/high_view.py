from pathlib import Path as P
d=P(__file__).parent
s="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>高阻拉门 ｜ 92、93 号对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f6;color:#173146;font:16px/1.6 "Microsoft YaHei",sans-serif}main{max-width:1140px;margin:auto;padding:28px}h1{font-size:30px;margin:6px 0 8px;line-height:1.3}header,nav,.bar{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
small,footer{color:#456679;font-size:14px}b{font-weight:600}.panel,.chart{background:white;padding:18px 20px;border:1px solid #d7e2e6;border-radius:12px}button{background:white;color:#244555;border:1px solid #b9cbd1;border-radius:6px;cursor:pointer;font:inherit;padding:6px 14px}button[aria-pressed=true]{background:#143f55;color:white}nav{margin:18px 0}section{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:16px 0}
table{width:100%;border-collapse:collapse;font-size:15px;text-align:right;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #e3eaed;padding:7px 3px;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:#637b85;font-weight:400}.bar{margin:4px 0 10px;flex-wrap:nowrap}.bar span{white-space:nowrap}.bar b{min-width:94px;font:600 19px Consolas,monospace}input{width:100%;accent-color:#127b72;min-width:0}svg{width:100%;display:block;overflow:visible;font:12px Arial}p{margin:6px 0}a{color:#096b75}.wide{overflow:auto}#result{margin:12px 0 0;color:#20556b}.legend{font-size:15px;display:flex;gap:15px;flex-wrap:wrap}.brand{font:600 13px monospace;color:#087d77;letter-spacing:2px}
@media(max-width:730px){main{padding:14px}h1{font-size:23px}.panel,.chart{padding:13px}section{grid-template-columns:1fr}table{min-width:615px}button{font-size:14px}.legend{gap:7px}}
</style><main><header><div><span class="brand">M1 + PIPER H　 /　 MUJOCO 3.3.0</span><h1>高阻拉门，第一处偏差在哪里？</h1></div><div><button id="b92">92 号</button> <button id="b93">93 号</button></div></header>
<p id="result"></p>
<nav><div class="legend" id="legend"></div><div><button id="early">前 8 秒</button> <button id="all">完整开启段</button></div></nav>
<div class="panel"><div class="bar"><span>时间</span><input type="range" min="0" aria-label="开启后时间" id="slide"><b id="ts"></b></div>
<div class="wide"><table><thead><tr><th>控制</th><th>门角 °</th><th>夹偏 mm</th><th>门净力 N</th><th>纵向位移 mm</th><th>夹口 mm</th><th>回正次数¹</th></tr></thead><tbody id="tb"></tbody></table></div>
<small>¹ 整段回正触发总数。拖动滑块查看同一时段。超出各自的有效时段后显示终止状态。</small></div>
<section id="charts"></section>
<footer><p>只显示双指抓稳后到开启结束或失败的部分。夹偏和净力分别取每 100 ms 内的 2 ms 物理样本峰值，两者未必同时出现。位姿取邻近的 20 ms 样本。红色虚线是原判据。纵向负值表示后退。</p>
<p>旧联动沿用 90 号版本。延后平滑在深度偏移触发后启用，提前平滑在起始反力触发时启用。两版均包含握持偏移回正和后段牵引。不是把插值单独加在旧版上。这两个案例用于开发，不能代替独立测评。</p>
<p><a href="high92.mp4">92 号第一版对照</a> · <a href="high93.mp4">93 号第一版对照</a> · <a href="full93.mp4">93 号提前平滑原速全程</a> · <a href="https://github.com/kaiwen123-yang/dog-and-arm/blob/main/reports/iros_20261215/high.md">主报告</a></p></footer></main>
<script>
const data=__CURVES__,colors=['#ba4a1a','#665ca6','#008674'],names=['旧联动','延后平滑','提前平滑'],$=s=>document.getElementById(s);
let scene=93,short=false,xmax;
function chart(t,j,y0,y1,limit,maxsec,idx){
 const x=u=>41+u/maxsec*438,y=v=>152-135*(v-y0)/(y1-y0);
 let a='<div class="chart"><b>'+t+'</b><svg viewBox="0 0 500 179" role="img" aria-label="'+t+'">';
 for(let z=0;z<5;z++){
 let p=(y1-y0)*z/4+y0,q=z*maxsec/4;
 a+='<path d="M41 '+y(p)+' H479" stroke="#dae5e8"/><text x="34" y="'+(y(p)+4)+'" text-anchor="end" fill="#506b78">'+(+p.toFixed(2))+'</text><text x="'+x(q)+'" y="173" text-anchor="middle" fill="#506b78">'+q.toFixed(1)+'s</text>'}
 if(limit!==null)a+='<path d="M41 '+y(limit)+' H479" stroke="#c33a36" stroke-dasharray="4 4"/>';
 data[scene].forEach((c,k)=>{
 let pts=c.data.filter(p=>p[0]<=maxsec).map(p=>x(p[0])+','+y(p[j])).join(' ');
 a+='<polyline points="'+pts+'" fill="none" stroke="'+colors[k]+'" stroke-width="2.1"/>';
 let p=c.data[idx];if(p)a+='<circle cx="'+x(p[0])+'" cy="'+y(p[j])+'" r="3.3" fill="'+colors[k]+'"/>'});
 a+='<path d="M'+x((idx+1)*.1)+' 12 V152" stroke="#0f3547" stroke-dasharray="3 3"/>';
 return a+'</svg></div>'}
function update(){
 let idx=+$('slide').value; $('ts').textContent=((idx+1)/10).toFixed(1)+' s';
 $('tb').innerHTML=data[scene].map((c,i)=>{let p=c.data[idx];
 return '<tr><td style="color:'+colors[i]+'"><b>'+names[i]+'</b></td>'+(p?p.slice(1).map(x=>'<td>'+x.toFixed(2)+'</td>').join(''):'<td colspan="5">'+(c.passed?'已开到位':'已越界终止')+'</td>')+'<td>'+c.turns+'</td></tr>'}).join('');
 $('charts').innerHTML=[['门角 · °',1,0,short?30:62,null],['夹偏 · mm',2,0,5.6,5],['机身纵向位移 · mm',4,-70,10,null],['门净力 · N',3,0,6.4,6]].map(p=>chart(...p,xmax,idx)).join('')}
function select(n,s){scene=n;short=s;let a=data[n];xmax=s?8:Math.ceil(Math.max(...a.map(c=>c.data.length))/10);$('slide').max=xmax*10-1;$('slide').value=54;
 for(let x of [92,93])$('b'+x).setAttribute('aria-pressed',x===n);
 $('early').setAttribute('aria-pressed',s);$('all').setAttribute('aria-pressed',!s);
 $('result').textContent=n+' 号旧版在 '+a[0].end.toFixed(2)+'° 时停止。提前平滑版用 '+(a[2].steps*.002).toFixed(2)+' 秒完成开启，全程终角 '+a[2].end.toFixed(2)+'°，开启期间双指接触未中断。';update()}
$('legend').innerHTML=names.map((n,i)=>'<b style="color:'+colors[i]+'">━ '+n+'</b>').join('');
$('b92').onclick=()=>select(92,short);$('b93').onclick=()=>select(93,short);$('early').onclick=()=>select(scene,true);$('all').onclick=()=>select(scene,false);$('slide').oninput=update;select(93,false)
</script></html>"""
(d/'high_review.html').write_text(s.replace('__CURVES__',(d/'high_curves.json').read_text()),encoding='utf8')

