"""Regenerate the local comparison using only the de-identified tables.

Offline HTML with two separate versions, a fixed-clock check, actual
body/reader intervals and the link between an early photo and its adoption.
No external assets, raw text, images, local credentials or service access.
"""
from argparse import ArgumentParser
from csv import DictReader
from html import escape
from pathlib import Path
from statistics import mean
from scripts.flexed_v8_joint_report import verify,METRICS
from scripts.flexed_v8_field_report import public,GROUPS,SOURCES
from scripts.flexed_v8_field_sensitivity import compare
from scripts.flexed_v8_flight_clocks import validate,check_cpu,percentiles
from scripts.flexed_v8_results_view import NAMES,segment
from scripts.flexed_v8_generalization import ARM

TARGETS=(
    ("找出库存最多的货架","先数清四架，等整排都确认后才可靠近最多的货架。并列的要全部读号。"),
    ("查通道，再查挂架","每处拍完全景就能顺便拍挂架，但只有确认通道畅通才可把挂架照片发给模型。"),
    ("查低库存货架","每处先数箱子。可以提前拍铭牌，收到少于三箱的结果后才可以发图读号。"),
    ("按编号寻找灭火器","找到指定校园点位后再核实挂架。找到并确认即可停止，不能猜编号。"),
    ("机柜裂纹巡检","查完所有机柜的正面。可以提前拍铭牌，确认相应机柜有裂纹才可送读。"),
    ("找同时符合两项的入口","要通道畅通且有灭火器。有实拍证据能排除一项便可跳过另一面，符合的点要两份证据。"),
    ("找出库存最少的货架","先完成整排盘点，等整排都确认后才可靠近并核查所有并列最少的铭牌。"))
CSS="""
*{box-sizing:border-box}body{margin:0;background:#f3f6f6;color:#183643;font:15.5px/1.66 system-ui,"Noto Sans CJK SC",sans-serif}
:root{--ink:#112f41;--dark:#144556;--teal:#00796c;--blue:#4268ab;--red:#ac382e;--edge:#dbe4e7}
header{background:var(--ink);color:white}header>div,main{max-width:1180px;margin:auto;padding:30px 34px}
header>div{padding-block:36px 25px}h1,h2,h3{margin:0;line-height:1.4}h1{font-size:clamp(23px,3vw,36px);font-weight:680}
.title{font-size:12px;letter-spacing:.16em;color:#8ce2cd;font-weight:670;margin-bottom:10px}
p{margin:8px 0}header p{color:#d0e2eb;max-width:890px;margin-top:12px}
nav,.line{display:flex;flex-wrap:wrap;align-items:center;gap:6px}nav{margin-top:22px}
button{font:inherit;font-weight:600;border:1px solid var(--edge);border-radius:7px;cursor:pointer;padding:7px 14px;color:var(--dark);background:white}
button[aria-pressed=true]{color:white;background:var(--dark);border-color:var(--dark)}
nav button{color:#c5e6e6;background:transparent;border-color:#47717b}
nav button[aria-pressed=true]{background:#9ae4ce;color:#0f3f40}
button:hover,summary:hover{filter:brightness(.96)}button:focus-visible,summary:focus-visible,.segment:focus-visible{outline:3px solid #e5ab44;outline-offset:2px}
.panel,details{padding:22px 26px;margin-bottom:17px;background:white;border:1px solid var(--edge);border-radius:13px}
h2{font-size:21px;margin-bottom:6px}h3{font-size:17px;margin-bottom:7px}
small,.hint{font-size:13px;color:#526977}.pill{display:inline-flex;background:#e1f2eb;color:#006659;padding:3px 9px;border-radius:6px;font-size:13px}
.switch{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:center}
.selector{font-size:14px}.selector button{padding:6px 12px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}
.card{background:#f4f7fa;border:1px solid #edf0f3;border-radius:10px;padding:15px}
.card.ours{background:#e3f4ee;border-color:#bde2d5}
.card .number{font-weight:650;font-size:28px;line-height:1.5;font-variant-numeric:tabular-nums}
.card .number small{font-weight:400}.card .cap{font-size:14px;margin-bottom:6px}
.card div+small{display:block;margin-top:3px}.good{color:#006d61}.bad{color:var(--red)}.muted{color:#516a7a}
.ruler{height:5px;background:#dbe5ea;border-radius:4px;margin:9px 0}.ruler div{height:100%;background:var(--blue);border-radius:4px}.ours .ruler div{background:var(--teal)}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}
th,td{text-align:right;border-bottom:1px solid #e2eaed;padding:10px 13px}th{font-weight:600;color:#455e6b;background:#f1f5f6}
td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:0}.cell{font-weight:650;color:#006e61;background:#e6f7ee}
tr.ours td{background:#e7f5f0}td .sub{margin-left:6px;font-size:12px;color:var(--red)}
a{color:#125664;text-underline-offset:4px}.rank{font-size:12px;color:#55707e;margin-right:8px}
details{padding:0}summary{padding:16px 22px;cursor:pointer;font-size:16px;font-weight:600}
summary small{float:right;font-weight:400;margin-top:3px}.inside{padding:0 22px 20px}
.intro{margin:0 0 14px;padding:10px 14px;border-left:3px solid #258775;background:#f0f7f5;font-size:14px}
.chart{min-width:700px;margin-top:8px;font-variant-numeric:tabular-nums}
.head,.track{display:grid;grid-template-columns:150px 1fr;gap:10px;align-items:center}
.track{border-bottom:1px solid #e4eaee;padding:11px 0;font-size:14px}
.bar,.scale{position:relative}.bar{height:50px;background:#f4f7fa;border-radius:5px}
.grid{height:100%;width:1px;background:#d7e1e6;position:absolute}
.scale{height:22px;font-size:12px;color:#61737c}.scale span{position:absolute;transform:translateX(-50%)}
.segment{position:absolute;display:block;height:18px;line-height:18px;top:5px;overflow:hidden;min-width:2px;font-size:11px;text-align:center;border-radius:2px;color:white;cursor:default}
.lower{top:27px}.move{background:#167b75}.photo{background:#e6a341;z-index:2}.model{background:#486bb0}.failed{background:var(--red)}
.legend{display:flex;gap:16px;flex-wrap:wrap}.legend i{display:inline-block;width:12px;height:9px;border-radius:2px;margin-right:6px}
.decision{margin-top:16px;display:grid;grid-template-columns:1fr 1fr;gap:14px}
.decision>div{border-radius:8px;background:#f5f8fa;padding:12px 15px;font-size:14px}
.decision b{display:block;margin-bottom:5px}.scope{color:#59717a;font-size:13px;margin-top:19px}footer{padding:0 0 18px}
section[hidden],.outcome[hidden]{display:none!important}
@media(max-width:820px){header>div,main{padding:18px 14px}.panel{padding:15px}.cards{grid-template-columns:repeat(2,1fr);gap:8px}.card{padding:10px}.card .number{font-size:22px}.decision{grid-template-columns:1fr}summary{padding:14px}summary small{float:none;display:block}.inside{padding:0 14px 14px}.head,.track{grid-template-columns:120px 1fr}th,td{padding:9px}.selector button{font-size:13px;padding:6px 8px}}
@media print{nav,.selector{display:none}body{background:white}.card,summary,.track{break-inside:avoid}details{break-before:auto}.chart{min-width:580px}}
"""


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(DictReader(f))


def data(stem,groups,second):
    def table(kind):
        return Path(str(stem)+"_"+kind+".csv")
    rows=(public if second else verify)(table("METRICS"),groups)
    intervals,decisions,cpu=map(lambda q:read_csv(table(q)),("INTERVALS","DECISIONS","CPU"))
    validate(intervals,rows)
    check_cpu(cpu,rows)
    key=lambda r:int(r["group"][-2:])
    if any(key(v) not in groups or v["task_pass"] not in ("True","False") for v in decisions):
        raise ValueError("Attempt outside cohort")
    for row in rows:
        if row["method"]!="flexed":
            continue
        part=[r for r in decisions if key(r)==key(row)]
        if (sum(r["dispatched"]=="True" for r in part)!=int(row["early"])
                or any(r["task_pass"]!=row["passed"] for r in part)
                or sum(r["decision"].startswith("P") and r["timely_accepted"]=="True"
                       for r in part)!=int(row["strict_early_material"])):
            raise ValueError("Unreconciled work")
    return ({n:{r["method"]:r for r in rows if key(r)==n} for n in groups},
            intervals,decisions,percentiles(cpu))


MODES=("含失败","四方都通过","统一每次 6 秒")
INSTRUCTIONS=(
    "按登记口径比较。每次失败占满 720 秒，点开任务可看实际停止时间。成功数保留全部任务。",
    "仅比较四方都交付完整证据的同一批任务。排除了失败，因此只能帮助诊断速度。",
    "固定实际动作和请求，假设每次推理均为 6 秒。失败仍占满 720 秒。只做敏感性检验，不预测换了时钟会做哪些动作。")


def ok(row):
    return row["passed"]=="True"


def header(book,idx):
    pick={n:b for n,b in book.items() if idx!=1 or all(map(ok,b.values()))}
    if not pick:
        return '<p>没有四方都通过的任务。</p>'
    key="fixed_6s" if idx==2 else "restricted_s"
    def avg(m,k):
        return mean(float(group[m][k]) for group in pick.values())
    lengths={m:avg(m,key) for m in ARM}
    parts=['<p class="hint">'+INSTRUCTIONS[idx]+'</p><div class="cards">']
    for m in ARM:
        kind=' ours' if m=="flexed" else ''
        count=sum(ok(group[m]) for group in pick.values())
        parts.append(f'<div class="card{kind}"><div class="cap">{NAMES[m]}　{count}/{len(pick)} 通过</div>'
                     f'<div class="number">{lengths[m]:.2f} <small>秒</small></div>'
                     f'<div class="ruler"><div style="width:{100*lengths[m]/max(lengths.values()):.3f}%"></div></div>'
                     f'<small>实测阻塞 {avg(m,"wait_s"):.2f} 秒<br>平均调用 {avg(m,"dispatched"):.2f} 次</small></div>')
    parts.append('</div><div class="scroll"><table><thead><tr><th>完整任务 · 秒</th>'+
                 ''.join(f"<th>{NAMES[m]}</th>" for m in ARM)+'</tr></thead><tbody>')
    for n,b in pick.items():
        low=min(float(row[key]) for row in b.values())
        title=TARGETS[(n-74)%7][0]
        parts.append(f'<tr><td><a href="#case-{n}"><span class="rank">{n}</span>{title}</a></td>')
        for m in ARM:
            sec=float(b[m][key])
            marker=' class="cell"' if ok(b[m]) and sec==low else ''
            add='' if ok(b[m]) else '<span class="sub">失败</span>'
            parts.append(f'<td{marker}>{sec:.2f}{add}</td>')
        parts.append('</tr>')
    parts.append('</tbody></table></div><p class="hint">浅绿表示该行用时最短且通过。点击任务名查看实测过程。</p>')
    remarks=[]
    for m in ARM[:-1]:
        wins=sum(float(g["flexed"][key])<float(g[m][key]) for g in pick.values())
        pct=100*(1-lengths["flexed"]/lengths[m])
        remarks.append(f'对 {NAMES[m]} 用时{"少" if pct>=0 else "多"} {abs(pct):.1f}%（{wins}/{len(pick)} 项更快）')
    return ''.join(parts)+'<p class="scope">FlexED 的均时比较　'+"　·　".join(remarks)+'</p>'


def timeline(n,book,intervals,actions):
    title,requirement=TARGETS[(n-74)%7]
    f=book["flexed"]
    seq=[v for v in intervals if int(v["group"])==n]
    limit=max(1.,max(float(v["elapsed_s"]) for v in seq))
    limit=20*(1+int(limit/20))
    text=[f'<details id="case-{n}"><summary><span class="rank">{n}</span>{title}'
          f'<small>FlexED {"通过" if ok(f) else "失败"} · 实际 {float(f["elapsed_s"]):.2f} 秒</small></summary>'
          f'<div class="inside"><p class="intro">{requirement}</p><div class="legend hint">']
    for key,label in [("move","飞行"),("photo","拍摄"),("model","模型请求"),("failed","请求失败")]:
        text.append(f'<span><i class="{key}"></i>{label}</span>')
    text.append('</div><div class="scroll"><div class="chart"><div class="head"><b>实测时间轴</b><div class="scale">')
    text.extend(f'<span style="left:{i*20}%">{i*limit//5} 秒</span>' for i in range(5))
    text.append('</div></div>')
    for m in ARM:
        r=book[m]
        badge='通过' if ok(r) else '<span class="bad">失败</span>'
        text.append(f'<div class="track"><div>{NAMES[m]}　{badge}<br><small>{float(r["elapsed_s"]):.2f} 秒 · '
                    f'{r["dispatched"]} 次请求</small></div><div class="bar">')
        text.extend(f'<div class="grid" style="left:{i*20}%"></div>' for i in range(1,5))
        text.extend(segment(v,limit) for v in seq if v["method"]==m)
        text.append('</div></div>')
    text.append('</div></div><p class="hint" aria-live="polite">上行是机身动作，下行是模型服务。移到色块上或用键盘聚焦可查时长。H 为起点，S 和 D 为两侧，R 为中转。</p>')
    text.append('<div class="scroll"><table><thead><tr><th>实测分解</th><th>拍照</th><th>判图张数 / 次</th>'
                '<th>动作时间</th><th>推理阻塞</th><th>动作与请求重叠</th><th>补核次数</th></tr></thead><tbody>')
    for m,r in ((k,book[k]) for k in ARM):
        widths=escape(r["question_widths"]) or "随控制回答"
        text.append(f'<tr><td>{NAMES[m]}</td><td>{r["shots"]} 张</td><td>{widths}</td>'
                    f'<td>{float(r["body_s"]):.2f} 秒</td><td>{float(r["wait_s"]):.2f} 秒</td>'
                    f'<td>{float(r["overlap_s"]):.2f} 秒</td><td>{r["repairs"]}</td></tr>')
    text.append('</tbody></table></div>')
    acts=[r for r in actions if int(r["group"][-2:])==n]
    w=sum(r["decision"]=="W" for r in acts)
    read=f['combined_jobs']
    change=('主动改变分组' if f['width_changed']=="True" else "沿用原来的提问宽度")
    text.append(f'<div class="decision"><div><b>FlexED 在等待时怎么做</b>保留原顺序 {w} 次，'
                f'本处备拍出发 {f["local_legs"]} 次，前往其他工作点 {f["next_legs"]} 次。'
                f'本处有 {f["strict_early_material"]} 张在回包前拍完并真正用于通过验收。'
                f'本趟全部判断耗时 {float(f["decision_ms"]):.2f} 毫秒。</div>'
                f'<div><b>材料有没有真正用上</b>{change}。实际合读 {read} 次，其中 {f["combined_evidence"]} 项读数成为交付证据。'
                f'{"完整交付。" if ok(f) else "未能通过独立验收。"}</div></div>')
    if acts:
        text.append('<div class="scroll"><table><thead><tr><th>正在等待的请求</th><th>选择</th><th>预计净省</th>'
                    '<th>目标</th><th>回包前已拍好</th><th>采用且通过</th></tr></thead><tbody>')
        for r in acts:
            choice=r["decision"].split("-")[0]
            label={"W":"等回复","P":"本处备拍","G":"先去他处","P+G":"先备拍再评估"}[choice]
            if r["applied_defer"]=="True" and r["prior_defer"]!="True":
                label+="，推迟复查"
            if r["cause"]=="calculation-limit":
                label+="（超时）"
            projected=r["expected_gain_s"]
            span=r["advance_shutter_s"]
            used='是' if r["kept_shutter"]=="True" else '否'
            target=escape(r["destination"]) or '—'
            text.append(f'<tr><td>第 {r["step"]} 次</td><td>{label}</td><td>'
                        + (f'{float(projected):.2f} 秒' if projected else '—')
                        + f'</td><td>{target}</td><td>'+('—' if not span else ('是' if float(span)>0 else '否'))+
                        f'</td><td>{used if span else "—"}</td></tr>')
        text.append('</tbody></table></div>')
    return ''.join(text)+'</div></details>'


def cohort(order,series):
    book,intervals,decisions,checks=series
    n=len(book)
    ours=[b["flexed"] for b in book.values()]
    total=lambda k:sum(int(r[k]) for r in ours)
    changed=sum(r["width_changed"]=="True" for r in ours)
    kept=sum(r["kept_shutter"]=="True" and r["decision"].startswith("G") for r in decisions)
    early=sum(r["timely_accepted"]=="True" and r["decision"].startswith("G") for r in decisions)
    coming=sum(r["dispatched"]=="True" and r["decision"].startswith("G") for r in decisions)
    if coming!=total("next_legs"):
        raise ValueError("Separate second-leg movements before summarizing")
    selector=''.join(f'<button data-mode="{i}" aria-pressed="{str(i==0).lower()}">{x}</button>'
                     for i,x in enumerate(MODES))
    cards=''.join(f'<div class="outcome" data-idx="{i}"'+(' hidden' if i else '')+'>'+header(book,i)+'</div>'
                  for i in range(3))
    count=sum(int(r.get("confirmations",0)) for b in book.values() for r in b.values())
    fix=sum(int(r.get("confirmed",0)) for b in book.values() for r in b.values())
    status=(f"三方共同补核 {count} 次，其中 {fix} 次得到一致的新读数。" if order else
            "本轮没有新版的独立标量补核步骤。")
    notes=('第二轮中，原版在第 83 组遇到服务过载。TypeFly 在第 82 组补核超时，在第 87 组读号时遇到过载。'
           '它后两次都通过重规划补齐了读数，按事先规则仍算失败。第 82 组 SRDrone 处理额外说明后重新规划，后续七次请求等了约 72 秒。'
           '因此，FlexED 的均时优势不能全部归于调度。' if order else
           '原版在第 78、79 组遇到过载，SRDrone 在第 78 组未完成交付。第 76 组 FlexED 的合读附带状态文字，重新交由控制器判读。'
           '第 80 组 FlexED 在飞控关门后等到 120 秒超时，随后恢复并通过。所有耗时均保留。')
    together=['<article class="panel"><h2>只比较双方都通过的任务</h2><p class="intro">'+notes+'</p>',
              '<div class="scroll"><table><thead><tr><th>对照程序</th><th>共同通过</th><th>对照均时</th>'
              '<th>FlexED 均时</th><th>更快</th><th>平均用时变化</th><th>平均少等</th><th>轮流去掉一类</th></tr></thead><tbody>']
    for m in ARM[:-1]:
        d=compare(book,m,"both")
        together.append(f'<tr><td>{NAMES[m]}</td><td>{d["positions"]} 类</td><td>{d["ref_s"]:.2f} 秒</td>'
                        f'<td>{d["flexed_s"]:.2f} 秒</td><td>{d["faster"]}/{d["positions"]}</td>'
                        f'<td>{-d["benefit_pct"]:+.1f}%</td><td>{d["blocked_gain_s"]:.2f} 秒</td>'
                        f'<td>{-d["max_leave_pct"]:+.1f}% 至 {-d["min_leave_pct"]:+.1f}%</td></tr>')
    together.append('</tbody></table></div><p class="hint">用时变化为负表示更快。最后一列是每次暂时去掉一类后重算的范围，跨过零表示结论会翻转。'
                    '原始结果全部保留。每对共同通过的任务不同，因此三行的 FlexED 均时可能不同。</p></article>')
    return (f'<section data-version="{order}"'+(' hidden' if order==0 else '')+'><article class="panel">'
            f'<div class="switch"><h2>第 {order+1} 轮 · {n} 类任务 / {4*n} 趟</h2>'
            f'<div class="line selector">{selector}</div></div>{cards}</article>' + ''.join(together) +
            '<article class="panel"><h2>哪些提前做的工作真正派上了用场</h2>'
            f'<p>FlexED 去本处另一侧备拍 {total("local_legs")} 次。'
            f'其中 {total("strict_early_material")} 张在答复前拍完，并用于通过验收。'
            f'提前去别处 {coming} 次，{kept} 张用于通过验收，其中 {early} 张在答复前拍完。</p>'
            f'<p>{changed} 趟主动调整提问宽度。包括 GPT 已经分好组的情况，共发出 {total("combined_jobs")} 次多图判读，'
            f'{total("combined_evidence")} 项读数进入报告。{status}</p>'
            f'<p class="hint">记录 {checks["count"]} 次本地计算。单次中位 {checks["median"]:.2f} 毫秒，'
            f'95% 不超过 {checks["p95"]:.2f} 毫秒，超出 40 毫秒 {checks["late"]} 次。开销已计入整趟时间。</p></article>'
            '<h2>逐趟查看原始时间线</h2><p class="hint">选择上表的任务，或直接展开下方各项。时间线只显示实际发生的活动。</p>'
            +''.join(timeline(n,b,intervals,decisions) for n,b in book.items())+'</section>')


JS="""
const arr=(s,p=document)=>Array.from(p.querySelectorAll(s));
function view(v){
 arr("section").forEach(s=>s.hidden=s.dataset.version!==v);
 arr("nav button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.version===v)));
}
arr("nav button").forEach(b=>b.onclick=()=>view(b.dataset.version));
arr(".selector button").forEach(b=>b.onclick=()=>{
 const s=b.closest("section");
 arr(".selector button",s).forEach(x=>x.setAttribute("aria-pressed",String(x===b)));
 arr(".outcome",s).forEach(x=>x.hidden=x.dataset.idx!==b.dataset.mode);
});
function expand(id){
 const target=document.getElementById(id);
 if(!target||target.tagName!=="DETAILS")return;
 view(target.closest("section").dataset.version);
 target.open=true;target.scrollIntoView({block:"start"});target.querySelector("summary").focus({preventScroll:true});
}
arr("a[href^='#case-']").forEach(a=>a.onclick=()=>expand(a.hash.slice(1)));
addEventListener("hashchange",()=>expand(location.hash.slice(1)));
expand(location.hash.slice(1));
for(const s of arr(".segment")) {
 const show=()=>s.closest(".scroll").nextElementSibling.textContent=s.title;
 s.onfocus=show;s.onmouseenter=show;s.onclick=show;
}
"""


def render(a,b):
    return ('<!doctype html><html lang="zh-Hans"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>FlexED V8 · 完整任务对照</title><style>'+CSS+'</style><body><header><div>'
            '<div class="title">FLEXED V8　/　开发实测</div><h1>机器人等回复时，做什么最划算？</h1>'
            '<p>同一任务、同一模拟场景，四种程序分别从起点出发。飞行、拍摄、等待、补查和返回都计时。'
            '每轮每类只有一个新布局。场景与版本同时变化，两轮单独看。</p>'
            '<nav aria-label="切换开发批次"><button data-version="0" aria-pressed="false">第一轮　74–80</button>'
            '<button data-version="1" aria-pressed="true">第二轮　81–87</button></nav></div></header>'
            '<main>'+cohort(0,a)+cohort(1,b)+'<footer class="hint">采用 GPT-6.1 Terra medium 和单机 CPU 飞行仿真。'
            'SRDrone 与 TypeFly 为原代码的平台适配。第一轮使用原先的现场反馈，第二轮更新了共同补核和飞行反馈，也调整了后续顺序选择。'
            '图中重叠、模型速度或个别任务的快慢不能单独证明调度收益。开发结果不用于独立正式验收。</footer>'
            '</main><script>'+JS+'</script></body></html>')


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("output",type=Path)
    a=p.parse_args()
    if a.output.suffix.lower()!=".html":
        p.error("Use an HTML output")
    page=render(data(METRICS.parent/"FLEXED_V8_JOINT",SOURCES,False),
                data(METRICS.parent/"FLEXED_V8_FIELD",GROUPS,True))
    with a.output.open("x",encoding="utf8") as f:
        f.write(page)
