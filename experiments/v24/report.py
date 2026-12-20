"""把 CSV 转成可在本地浏览器检查的离线报告，无需额外软件包。"""
import csv,json
from pathlib import Path
out=Path('logs/audit24')
def read(file):
    with (out/file).open() as f:
        return list(csv.DictReader(f))
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>RLpick · 抓取奖励审计</title>
<style>
body{background:#f3f6fa;color:#17324c;font:15px/1.6 sans-serif;margin:3%}h1{margin:0}b{color:#007167}select,input,button{font:inherit;padding:6px;margin:5px;border:1px solid #b8cada;border-radius:5px;background:white;color:inherit}
section{background:white;padding:14px 22px;margin-top:16px;border-radius:10px}table{border-collapse:collapse;width:100%;white-space:nowrap;font:14px/1.6 monospace;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:7px;border-bottom:1px solid #e3e9ef}th{position:sticky;top:0;background:#163650;color:white}td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#ddf2ef;cursor:pointer}.neg{color:#b13325}.pos{color:#006e58}.scroll{overflow:auto;max-height:49vh}small{color:#516577}#detail{display:flex;gap:22px;flex-wrap:wrap}#detail table{width:auto}#detail td{min-width:78px}
</style>
<h1>RLpick　抓取与抬升奖励审计</h1>
<p>Isaac Sim 5.1　·　1,575 条物理轨迹　·　175 个起点与动作组合　·　每组 9 个方块位置　·　折扣率 0.997</p>
<section><b>怎么读</b>　比较同一条物理轨迹在 V23 和 V24 下的收益。动作名代表试图执行的指令，实际结果看夹持步数、有效净空和达标率。下表包含诊断脚本和历史策略，不代表从零训练成功率。<br>
四角复核共 700 条，旧版最低成功分 13.14，最高失败分 13.75。新版最低成功分 10.19，最高失败分 4.89。位置复核仍使用同一批动作模板。<br>
<small>掌心接近和指位按相对初始值的折扣差分计分。有效夹持满 15 步且最后 6 步方块底面离桌至少 100 mm 才成功。另有 90 条外力测试见同目录 external.csv。原始窗口为 180 步，首次成功或掉桌时停止计分。</small></section>
<section>
<select id="mode"><option>9 次均值</option><option>单条轨迹</option></select>
<select id="start"><option value="mid">中距离</option><option value="short">短距离</option><option value="close">近处对照</option><option value="home">标准姿态</option><option value="">全部起点</option></select>
<select id="src"><option value="">全部动作</option><option value="physics">基本动作</option><option value="stress">抓取干扰</option><option value="split">单项分离</option></select>
<input id="q" placeholder="检索动作，如 松手、hold"><span id="n"></span>
<div class="scroll"><table><thead><tr><th>动作</th><th>起点</th><th>偏移号</th><th>达标率</th><th>夹持步数</th><th>有效净空 mm</th><th>撑桌 N</th><th>近桌横移 mm</th><th>旧收益</th><th>新收益</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section><b id="title"></b>　点击任意行查看各项折扣收益<div id="detail"></div>
<small>偏移号按 X 再 Y 排列，每轴取 −1、0、+1 mm，编号 0、2、6、8 为复核组。夹持步数为最长连续记录。横移按净空小于 3 mm 时的最大水平位移统计。总收益用未舍入值计算。</small></section>
<script>
const data=DATA, names=NAMES;
const el=id=>document.getElementById(id), fmt=v=>(+v).toFixed(3);
const label=r=>names[r.case]||r.case.replace('hold','停止动作于步 ').replace('wait','等待步数 ').replace('lose','松手于步 ');
const cell=v=>'<td class="'+(v<0?'neg':'pos')+'">'+fmt(v)+'</td>';
function detail(r){
el('title').textContent=label(r)+' · '+r.start+' / '+r.case;
el('detail').innerHTML=['old','new'].map((p,i)=>'<table><tr><th colspan="2">V'+(23+i)+'</th></tr>'+Object.keys(r).filter(k=>k.startsWith(p+'_')&&!k.endsWith('_sum')).map(k=>'<tr><td>'+names[k.slice(4)]+'</td>'+cell(r[k])+'</tr>').join('')+'<tr><td>总计</td>'+cell(r[p])+'</tr></table>').join('')}
function refresh(){
const list=data[el('mode').selectedIndex].filter(r=>(!el('start').value||r.start==el('start').value)&&(!el('src').value||r.source==el('src').value)&&(r.case+label(r)).includes(el('q').value));
el('n').textContent=list.length+' 行';
el('rows').innerHTML=list.map(r=>'<tr><td>'+label(r)+' · '+r.case+'</td><td>'+r.start+'</td><td>'+(r.offset??'—')+'</td><td>'+((r.passed=='True'?1:r.passed=='False'?0:+r.passed)*100).toFixed(1)+'%</td>'+['hold','height_mm','table_N','push_mm'].map(k=>'<td>'+fmt(r[k])+'</td>').join('')+cell(r.old)+cell(r.new)+'</tr>').join('');
Array.from(el('rows').children).forEach((tr,i)=>tr.onclick=()=>detail(list[i]));
if(list.length)detail(list[0]);else{el('title').textContent='无匹配动作';el('detail').innerHTML=''}}
document.querySelectorAll('select,input').forEach(x=>x.oninput=refresh);refresh()
</script></html>"""
names=dict(zip('idle away early squeeze oscillate descend hover offset rotate press push swipe tap pinch reopen cycle one_side wrong_side weak strong slow normal fast drop retry partial stall shake policy noisy natural late jitter zonly manual arm curl extend search wrist side crush hoverout'.split(),
'静止 远离 提前闭合 用力闭合 上下往返 下降对准 悬停 偏移 旋转扰动 压桌 推动 横扫 轻触 捏合 重新张开 反复开合 单侧接触 错侧 弱夹 强夹 慢速 常速 快速 掉落尝试 再试 部分抬升尝试 停滞尝试 摇晃 历史策略 随机噪声 接近后执行策略 延迟闭合 左右抖动 仅竖直平移 手写定时动作 只动手臂 弯指 伸指 随机手指 转腕 侧移 直压 竖直往返'.split()))
names.update(approach='接近',height='新高度',held_height='保持高度',lift_bonus='成功',table_collision='撑桌',failure='掉桌',reach='掌心',fingers='指位',grip='对捏',lift='净空',success='成功',collision='撞桌',fall='掉桌',jerk='指令跳变',push='推块',pinch='夹持')
(out/'report.html').write_text(page.replace('DATA',json.dumps([read('cases.csv'),read('episodes.csv')])).replace('NAMES',json.dumps(names,ensure_ascii=False)))
