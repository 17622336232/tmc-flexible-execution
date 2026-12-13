"""Produce a self-contained local timeline from immutable, scored V8 runs.
Only relative seconds, action classes, anonymous case keys and summary measures leave the reader.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
from research.flexed_v8.referee import read,lines,score
from scripts.flexed_v8_attribution import fixed_order
from scripts.flexed_v8_evaluation import local_events, multi_source_count

DESCRIPTION={
    "01":("三视角","房屋 56 · 看椅子、窗户和电视","依次检查三个方向，最终停在右侧。FlexED 的第三张照片在等待中取得，最终交付。"),
    "02":("顺序与许可","房屋 29 和 56 · 共四项","允许与禁止提前拍摄的任务只有权限不同。还包括反向任务和无改序机会的单图。SRDrone 的单图位置没有足够预留，未启动。"),
    "03":("仓库双条件","仿真仓库 · 红、蓝、绿货箱","红色确定后才能查蓝色，蓝色确认后才允许到左侧拍摄。FlexED 没有改序，SRDrone 因漏项失败。"),
    "04":("仓库修复","仿真仓库 · 三个修改项","首次记录时允许登记尚未触发的任务。FlexED 省去了一次只决定移动的请求。SRDrone 修正前后使用同一评分。"),
    "05":("反向终点","两间房屋 · 相反终点","保留原来的困难图。右侧结束的任务中，五个方法都没能正确交付沙发判断。"),
    "06":("条件与必查","房屋 56 · 必查右侧、按需查左侧","两条任务仅调换触发条件。FlexED 一次先查必做项，另一次先取得条件材料。两次都严格通过。共同优化自然合问，少了一次请求。"),
    "07":("交换必查侧","房屋 56 · 必查左侧、按需查右侧","第一项里 FlexED 等首个回答时超时，失败计入总成绩。第二项里 GPT 自己提出先去左侧，调度器保留了这个选择。"),
    "08":("两项合问","房屋 56 · 最后两项","两个方向均通过。模型自己提出移动后合问。两项都没有额外改序，时间差不能归因于调度器。"),
    "09":("相同原版提示","房屋 56 · 原版与增强调度","两边使用相同的原版系统提示。左侧均由模型先决定移动。右侧 FlexED 第一次回包未通过结构校验，受限用时记为 300 秒。")}
TASK={"three-views":"三项独立检查","reverse":"反向三视角","permitted":"可以提前拍","forbidden":"禁止提前拍","direct":"单图交付",
    "chain":"两次条件放行","end-left":"停在左侧","end-right":"停在右侧","if-present":"有椅子时加查","if-absent":"没椅子时加查",
    "pair-left":"左侧窗户","pair-right":"右侧电视","plain-left":"左侧窗户","plain-right":"右侧电视"}
METHODS={"original":"原版 GPT","common":"共同优化","typefly":"TypeFly","srdrone":"SRDrone","flexed":"FlexED"}
# The studies are versioned. A partial export must not silently
# present itself as the whole series.
BLOCKS=tuple(("warehouse" if i in (3,4) else "matched")+"-v8-%02d"%i for i in range(1,10))
CALIBRATIONS=("medium-calibration-01","medium-pair-01","medium-joint-02")


def check_attempts(sends,records,cap):
    """A failed attempt still consumes one reservation. No credentials are read."""
    if not sends or len(sends)!=len(records) or len(sends)>cap:
        raise ValueError("Missing or over-budget dispatch")
    errors=0
    last=0.
    for i,(s,r) in enumerate(zip(sends,records),1):
        if (s["reservation"]!=i or r["logical_job_attempt"]!=i
                or not i<=s["limit"]<=cap
                or s["model"]!=r["model"] or r["model"]!="gpt-6.1-terra"
                or s["reasoning_effort"]!=r["reasoning_effort"] or r["reasoning_effort"]!="medium"
                or s["image_sha256"]!=r["image_sha256"]
                or not last<=r["dispatched_monotonic_seconds"]<=r["return_monotonic_seconds"]
                or bool(r.get("error"))==bool(r.get("output"))):
            raise ValueError("Dispatch or receipt conflict")
        last=r["return_monotonic_seconds"]
        errors+=bool(r.get("error"))
    return errors


def accounting(root):
    """Verify all task, controller calibration and fixed-picture dispatches separately."""
    totals=defaultdict(int)
    for name in BLOCKS+CALIBRATIONS:
        p=root/name
        reg=read(p/"registration.json")
        summary=read(p/"summary.json")
        fixed="arm_order" not in reg
        cfg=reg if fixed else reg["config"]
        if cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium":
            raise ValueError("Unexpected registered model")
        if fixed:
            slots={p/k:(1,v) for k,v in reg["inputs"].items()}
            if sorted(x["id"] for x in summary)!=sorted(reg["inputs"]):
                raise ValueError("Incomplete fixed-image calibration")
        else:
            slots={p/c/m/"private/robot":(cfg["per_arm"],None) for c,m in reg["arm_order"]
                   if (p/c/m/"grade.json").is_file()}
            if len(slots)!=summary["sealed"]:
                raise ValueError("Slot count differs from registry")
        for f in ("sends.jsonl","model_calls.jsonl"):
            if set(p.rglob(f))!={robot/f for robot in slots}:
                raise ValueError("Unmatched request log in "+name)
        used=0
        for robot,(cap,ref) in slots.items():
            records=lines(robot/"model_calls.jsonl")
            totals["service_errors"]+=check_attempts(lines(robot/"sends.jsonl"),records,cap)
            if fixed:
                payload,images,prompt=((ref[0],ref[1],reg["system_sha"]) if isinstance(ref,list)
                                       else (ref["payload"],ref["images"],ref["prompt"]))
                r=records[0]
                if (r["input"],r["image_sha256"],r["instructions_sha256"])!=(payload,images,prompt):
                    raise ValueError("Fixed-image inputs differ from preregistration")
            else:
                grade=read(robot.parents[1]/"grade.json")
                if len(records)!=grade["calls"]:
                    raise ValueError("Attempt count differs from grade")
            used+=len(records)
        if used>cfg["max_sends"] or (not fixed and used!=summary["used"]):
            raise ValueError("Block accounting mismatch")
        totals["development" if name in BLOCKS else "fixed_picture" if fixed else "controller"]+=used
    totals["calibration"]=totals["fixed_picture"]+totals["controller"]
    totals["total"]=totals["calibration"]+totals["development"]
    return dict(totals)


def critical_pairs(table):
    """Paired, per-revision sensitivity from the shareable CSV only.

    Every operation is held fixed and the single service slot costs 6 seconds
    per completed request. A still lower (unattainable) bound removes even
    the first photo, every local computation, all extra motion and setup.
    A failed task retains the deadline in both scenarios. This prices
    serialized calls and is not a bound for a different policy or success set.
    """
    groups=defaultdict(dict)
    for r in table:
        b,c,m=r["block"],r["case"],r["method"]
        if (c,m) in groups[b]:
            raise ValueError("Duplicate task or method")
        if r["status"]=="not-started":
            groups[b][c,m]=None
            continue
        if r["status"]!="sealed" or r["strict"] not in ("True","False"):
            raise ValueError("Unsettled row")
        n=int(r["calls"])
        actual=float(r["capped_s"])
        if r["strict"]=="True":
            fixed=float(r["same_route_6s"])
            floor=6.*n
        else:
            if r["same_route_6s"] or actual!=300.:
                raise ValueError("Failed position must retain its cap")
            fixed=floor=actual
        if not (0<=n and 0<=floor<=fixed+.0001 and 0<fixed<=300 and 0<actual<=300):
            raise ValueError("Impossible single-slot time")
        groups[b][c,m]=(actual,fixed,floor)
    results={}
    for b,rows in groups.items():
        cases=sorted(c for c,m in rows if m=="flexed" and rows[c,m])
        report=results[b]={}
        for method in METHODS:
            if method=="flexed":
                continue
            ids=[c for c in cases if rows.get((c,method))]
            if not ids:
                continue
            def average(m,i):
                return sum(rows[c,m][i] for c in ids)/len(ids)
            base=average(method,1)
            selected=average("flexed",1)
            minimum=average("flexed",2)
            report[method]=dict(paired=len(ids),cases=ids,
                observed=1-average("flexed",0)/average(method,0),
                baseline_6s=base,flexed_6s=selected,service_floor_6s=minimum,
                reduction_6s=1-selected/base,ceiling_6s=1-minimum/base,
                target_6s=.8*base,even_perfect_overlap_insufficient=minimum>.8*base+1e-4)
    return results


def public_check(table):
    with table.open(encoding="utf-8") as fp:
        rows=list(csv.DictReader(fp))
    summary=critical_pairs(rows)
    configs=[read(p) for p in Path("config").glob("flexed_v8_*.json")]
    expected={(r["id"],c["id"],m) for r in configs if r["id"] in BLOCKS
              for c in r["cases"] for m in c["order"]}
    present={(r["block"],r["case"],r["method"]) for r in rows}
    if set(summary)!=set(BLOCKS) or expected!=present:
        raise ValueError("Missing registered comparisons")
    print("block         comparator n  observed%  repriced%  ceiling%    ref_s  FlexED_s   floor_s")
    for b,report in summary.items():
        for m,r in report.items():
            print(f'{b:<17}{m:<10} {r["paired"]:>1}  {r["observed"]*100:9.2f}'
                  f' {r["reduction_6s"]*100:10.2f} {r["ceiling_6s"]*100:9.2f}'
                  f' {r["baseline_6s"]:8.2f} {r["flexed_6s"]:9.2f} {r["service_floor_6s"]:9.2f}')
    return summary


def dataset(csv_file,root):
    cases={}
    seen=set()
    with csv_file.open() as fp:
        for row in csv.DictReader(fp):
            block,item,method=(row[k] for k in ("block","case","method"))
            if block not in BLOCKS or method not in METHODS or item not in TASK:
                raise ValueError("Unexpected study position")
            code=block[-2:]
            if code not in cases:
                title,scope,detail=DESCRIPTION[code]
                cases[code]=dict(title=title,scope=scope,note=detail,tasks={})
            tasks=cases[code]["tasks"]
            dest=tasks.setdefault(item,dict(label=TASK[item],rows={}))["rows"]
            if method in dest:
                raise ValueError("Duplicate slot")
            path=root/block/item/method
            reg=read(root/block/"registration.json")
            if [item,method] not in reg["arm_order"]:
                raise ValueError("Unregistered position")
            seen.add((block,item,method))
            if row["status"]=="not-started":
                if path.exists():
                    raise ValueError("Unscored attempt")
                dest[method]=None
                continue
            cfg=reg["config"]
            spec=next(c for c in cfg["cases"] if c["id"]==item)
            g=score(path,spec,cfg)
            if row["status"]!="sealed" or str(g["strict"])!=row["strict"]:
                raise ValueError("Changed task status")
            if g!=read(path/"grade.json") or any(not abs(g[k]-float(row[k]))<=1e-4 for k in (
                                "elapsed_s","capped_s","wait_s","calls","overlap_s")):
                raise ValueError("Changed V8 measurements")
            start=read(path/"result.json")["started"]
            robot=path/"private/robot"
            def span(a,b,k):
                return [round(a-start,4),round(b-start,4),k]
            calls=lines(robot/"model_calls.jsonl")
            events=[span(r["dispatched_monotonic_seconds"],r["return_monotonic_seconds"],
                         "service-error" if r.get("error") else "request") for r in calls]
            events.extend(span(r["start"],r["end"],r["kind"]) for r in lines(robot/"physical.jsonl"))
            if any(a<-.01 or b<a or b>g["elapsed_s"]+.1 for a,b,k in events):
                raise ValueError("Out-of-range service or physical action")
            alt={str(n):fixed_order(path,float(n)) for n in (3,6,12,30)} if g["strict"] else {}
            error=row["error_categories"]
            if (error!="|".join(sorted({e.partition(":")[0] for e in g["errors"]}))
                    or int(row["multi_source_calls"])!=multi_source_count(calls)
                    or int(row["early_cited"])!=len(g["early_delivered"])
                    or (alt and not abs(alt["6"]-float(row["same_route_6s"]))<=1e-4)):
                raise ValueError("Changed delivery or timing claim")
            if method=="flexed":
                trace=local_events(path,g)
                if (("|".join(trace["actions"]) or "none")!=row["intervention"]
                        or "|".join(trace["orders"])!=row["joint_order"]):
                    raise ValueError("Changed intervention")
            note=("通过" if g["strict"] else
                  "请求超时" if "timeout" in error else "判断错误" if "wrong" in error else
                  "回包校验未通过" if "unsupported_output" in error else "未完整交付")
            dest[method]=dict(ok=g["strict"],note=note,events=events,alt=alt,
                   change=row["intervention"],route=row["joint_order"],
                   time=g["elapsed_s"],cap=g["capped_s"],
                   wait=g["wait_s"],overlap=g["overlap_s"],
                   calls=g["calls"],early=len(g["early_delivered"]),multi=int(row["multi_source_calls"]))
    expected={(block,c,m) for block in BLOCKS for c,m in read(root/block/"registration.json")["arm_order"]}
    if seen!=expected:
        raise ValueError("Do not omit an attempt")
    return dict(groups=cases,names=METHODS,accounting=accounting(root))

HTML=r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>FlexED V8 · 实验时间线</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#142641;font:15px/1.58 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:31px 26px 54px} h1{margin:8px 0 10px;letter-spacing:-1.1px;font-size:31px;line-height:1.25}h2{margin:0;font-size:21px}p{margin:.55em 0}header p{max-width:860px}
small,footer,.muted,caption{color:#53647b;font-size:13px}b,strong{font-weight:670}.tag{letter-spacing:1px;font-size:12px;font-weight:700;color:#046a65}
header{margin-bottom:23px}.summary{display:flex;gap:16px;flex-wrap:wrap;margin:14px 0}
.summary span{display:flex;gap:8px;align-items:baseline;color:#48617a}
.summary b{font-size:22px;color:#132d49}
section{margin-top:14px;padding:21px 24px;border:1px solid #d7e0e9;border-radius:14px;background:white}
label,.legend,.actions{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.actions{gap:10px;justify-content:space-between}
select,button{font:inherit;color:inherit;cursor:pointer;border-radius:7px;border:1px solid #c7d4dd;padding:6px 10px;background:white;max-width:100%}
select:focus-visible,button:focus-visible{outline:3px solid #3585c1}
nav{display:flex;flex-wrap:wrap;gap:6px}nav button{font-size:14px;border-color:transparent;background:#e5ebf2;padding:8px 12px}
button.on{background:#173651;color:white}button:hover:not(.on){background:#d6e2ef}
.description{min-height:2.5em;color:#36516c}
#studies th,#studies td{padding:7px 10px}
#studies tbody tr.current{background:#eef5fc}
#studies td:nth-child(6),#studies th:nth-child(6){background:#e3f5f1;color:#045752;font-weight:660}
#studies small{margin-right:7px}
#studies td:not(:first-child){font-size:14px}
#studies td:nth-last-child(1){text-align:center}
#studies th:last-child{text-align:center}
#studies{margin:0 0 20px}
#studies h2{margin-bottom:6px}
#studies table{margin-top:7px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;min-width:620px}
td,th{padding:9px 10px;text-align:right;border-bottom:1px solid #e5ebf3}th{color:#52667d;font-size:13px;font-weight:550}td:first-child,th:first-child{text-align:left}
tr.ours{background:#e3f5f1;color:#045752;font-weight:650}
.fail{color:#b8371e;font-weight:650}
.legend{gap:16px;margin:14px 0 8px;font-size:13px}.legend span::before{content:"";display:inline-block;width:11px;height:11px;border-radius:3px;background:var(--c);margin-right:6px}
.chart{min-width:650px}.lane{display:grid;grid-template-columns:104px 1fr 108px;gap:10px;border-top:1px solid #edf1f5;align-items:center;padding:10px 0}
.lane.active{color:#035f59;font-weight:650}.track{height:34px;position:relative;background:repeating-linear-gradient(to right,#dde4ee 0,#dde4ee 1px,transparent 1px,transparent 20%)}
.ev{position:absolute;top:0;height:15px;border-radius:3px;min-width:2px;background:#4172b8;border-right:1px solid white}
.ev.move,.ev.photo{top:18px;background:#148573;height:13px}.ev.photo{background:#d98b24}.ev.service-error{background:#c8553e}
.ticks{display:flex;justify-content:space-between;font-size:11px;color:#60748b}.axis{padding:0;border:0}.status{text-align:right;font-size:13px}
.footnote{margin-top:12px;color:#53647b;font-size:13px}footer{margin-top:18px;padding:0 4px}
#contrast{padding:12px 14px;background:#eff5fc;color:#294362;border-radius:8px;margin-top:13px}
@media(max-width:640px){main{padding:19px 12px}section{padding:14px 12px}h1{font-size:25px}h2{font-size:18px}td,th{padding:8px}body{font-size:14px}}
</style>
<main>
<header><div class="tag">FLEXED &nbsp; / &nbsp; V8 &nbsp; · &nbsp; 2026-12-14</div>
<h1>机器人把等待时间用在了哪里？</h1>
<p>真实 GPT-6.1 Terra medium 与软件仿真。第六组展示了根据条件主动改序。第八组用时短，但合问由 GPT 自己提出。第七组和第九组各有一次首问失效。现有数据还不能证明整项用时能稳定减少 20%，也不能排除成功率下降。</p>
<div class="summary" id="overview"></div></header>
<section id="studies">
<h2>九组开发结果</h2>
<p class="muted">每格显示通过数 / 实跑数和平均受限秒数。失败计 300 秒。最后一列只统计 FlexED 真正改变的回合。横线表示该组未设置此对照。</p>
<div class="scroll"><table><thead><tr><th>任务</th><th>原版 GPT</th><th>共同优化</th><th>TypeFly</th><th>SRDrone</th><th>FlexED</th><th>实际改序</th></tr></thead><tbody id="matrix"></tbody></table></div>
<p class="footnote" id="use"></p>
</section>
<nav id="groups" aria-label="选择开发实验"></nav>
<section>
<div class="actions"><h2 id="scope"></h2><label>用时口径<select id="measure"><option value="cap">失败计 300 秒</option><option value="time">实际用时</option><option value="3">每问 3 秒 · 模拟</option><option value="6">每问 6 秒 · 模拟</option><option value="12">每问 12 秒 · 模拟</option><option value="30">每问 30 秒 · 模拟</option></select></label></div>
<p class="description" id="note"></p>
<div class="scroll"><table><thead><tr><th>方法</th><th>通过</th><th id="timing">受限秒</th><th>阻塞秒</th><th>请求数</th><th>重叠秒</th><th>提前照片采用数</th></tr></thead><tbody id="body"></tbody></table></div>
<p id="contrast" aria-live="polite"></p><div class="footnote" id="basis"></div>
</section>
<section><div class="actions"><h2>单项实测时间线</h2><label>任务<select id="task"></select></label></div>
<p id="contribution" class="description"></p>
<div class="legend"><span style="--c:#4172b8">模型请求</span><span style="--c:#148573">移动</span><span style="--c:#d98b24">拍照</span><span style="--c:#c8553e">服务异常</span></div>
<div class="scroll"><div class="chart" id="graph"></div></div>
<p class="footnote">上排是服务时间，下排是实际动作。上下对齐的时段表示同时进行。留白包括请求准备和本地执行。指向色块可看起止时间，极短动作保留最小可见宽度。横轴单位为秒。</p>
<div class="scroll"><table><thead><tr><th>方法</th><th>交付</th><th>实际秒</th><th>受限秒</th><th>阻塞秒</th><th>请求数</th><th>多图合答次数</th></tr></thead><tbody id="detail"></tbody></table></div></section>
<footer>九组采用开发过程中不同的实现版本，保留全部失败，不能直接合并排名。共同优化与对应组的 FlexED 共用扩展回复格式，关闭调度。第九组两边均使用 GPT 原版提示。TypeFly 和 SRDrone 适配了相同相机与 GPT 视觉接口。多图合答表示一次回复中至少两项新记录绑定不同照片。所有统计均在本地生成，无网络请求。</footer>
</main>
<script>
const data=__DATA__;
const by=id=>document.getElementById(id), methods=Object.keys(data.names);
const labels={move:"移动",photo:"拍照",request:"模型请求","service-error":"回包异常"};
const num=x=>Number(x).toFixed(2);
const mean=(rs,fn)=>rs.reduce((s,r)=>s+fn(r),0)/rs.length;
const keys=Object.keys(data.groups).sort();
let selected="09";
let all=keys.flatMap(k=>Object.values(data.groups[k].tasks).flatMap(t=>Object.values(t.rows)));
let closed=all.filter(Boolean);
by("overview").innerHTML=[[keys.length,"组开发对照"],[closed.length,"个封存回合"],[all.length-closed.length,"个未启动"],[data.accounting.development,"次对照请求"],[data.accounting.calibration,"次标定请求"],[data.accounting.service_errors,"次服务异常"]].map(r=>"<span><b>"+r[0]+"</b>"+r[1]+"</span>").join("");
const row=(m,cells)=>'<tr class="'+(m==="flexed"?"ours":"")+'"><td>'+data.names[m]+"</td>"+cells.map(v=>"<td>"+v+"</td>").join("")+"</tr>";
function indexTable(){
 const flex=keys.flatMap(k=>Object.values(data.groups[k].tasks).map(t=>t.rows.flexed)).filter(Boolean);
 const changed=flex.filter(r=>r.change!=="none");
 by("use").textContent=flex.length+" 个 FlexED 回合中，"+changed.length+" 个改序，其中 "+changed.filter(r=>r.ok).length+" 个成功。"+flex.filter(r=>r.early).length+" 个成功回合采用了共 "+flex.reduce((s,r)=>s+r.early,0)+" 张提前取得的照片。第 02 组 SRDrone 少一个未启动位置。选择下方组别可查原始用时和时间线。";
 by("matrix").innerHTML=keys.map(k=>{
   const g=data.groups[k], tasks=Object.values(g.tasks);
   const same=tasks.filter(t=>t.rows.flexed?.change&&t.rows.flexed.change!=="none").length;
   const cells=methods.map(m=>{
     const rows=tasks.map(t=>t.rows[m]).filter(Boolean);
     if(!rows.length)return "<td>—</td>";
     const n=rows.filter(r=>r.ok).length;
     return '<td><small class="'+(n===rows.length?"":"fail")+'">'+n+"/"+rows.length+"</small>"+num(mean(rows,r=>r.cap))+"</td>";
   }).join("");
   return '<tr class="'+(selected===k?"current":"")+'"><td>'+k+" "+g.title+"</td>"+cells+"<td>"+same+"/"+tasks.length+"</td></tr>";
 }).join("");
}
function choose(k){
 selected=k;
 indexTable();
 const group=data.groups[k];
 by("scope").textContent=k+" · "+group.scope;
 by("note").textContent=group.note;
 by("groups").innerHTML="";
 for(let v of keys){let b=document.createElement("button");b.textContent=v+" "+data.groups[v].title;b.className=k===v?"on":"";b.setAttribute("aria-pressed",k===v?"true":"false");b.onclick=()=>choose(v);by("groups").appendChild(b);}
 by("task").innerHTML=Object.keys(group.tasks).map(t=>'<option value="'+t+'">'+group.tasks[t].label+"</option>").join("");
 aggregate();chart();
}
function aggregate(){
 const tasks=Object.values(data.groups[selected].tasks), mode=by("measure").value;
 const simulated=!["time","cap"].includes(mode);
 by("timing").textContent=mode==="cap"?"受限秒":mode==="time"?"实际秒":"重算秒";
 const values={};
 by("body").innerHTML=methods.map(m=>{
  const rs=tasks.map(t=>t.rows[m]).filter(Boolean);
  if(!rs.length)return "";
  const wins=rs.filter(x=>x.ok).length;
  const cost=mean(rs,x=>simulated?(x.ok?x.alt[mode]:300):x[mode]);
  values[m]=cost;
  const ratio=wins+"/"+rs.length;
  return row(m,[wins===rs.length?ratio:'<span class="fail">'+ratio+'</span>',num(cost),num(mean(rs,x=>x.wait)),String(+mean(rs,x=>x.calls).toFixed(2)),num(mean(rs,x=>x.overlap)),rs.reduce((s,x)=>s+x.early,0)]);
 }).join("");
 const m=values.original?"original":"common",v=values[m]-values.flexed;
 by("contrast").textContent="按所选口径，FlexED 比"+data.names[m]+(v>0?"少用":"多用")+num(Math.abs(v))+" 秒（"+num(Math.abs(v)*100/values[m])+"%）。"+(selected==="06"?"这组实际时差中，平均约 8.48 秒来自服务总时长不同。":selected==="07"?"超时发生在任务首次提案之前，保留在该组结果内。":selected==="08"?"两项均由 GPT 自行发起移动，没有调度器干预。":selected==="09"?"实际秒数较短包含一次提前失败，必须同时查看成功率和受限时间。":"");
 by("basis").textContent=(simulated?"模拟只更改第三列。成功任务沿原有动作顺序替换服务时长，失败仍计 300 秒，不能推断另一条路线的实际结果。":mode==="cap"?"受限用时保留全部失败，每次失败按 300 秒计。":"实际用时包含失败前花费的时间，快速失败也可能拉低均值。")+" 阻塞、请求和重叠取实测均值，采用数为总数。分母不同时不能直接排名。";
}
function chart(){
 const task=data.groups[selected].tasks[by("task").value];
 const r=task.rows.flexed;
 const meanings={"advance":"等待判断时开始转向","early-turn":"提前回到规定终点","defer":"推迟尚未发送的判读，再用两张照片合问","release":"收到许可后直接执行已有提案，跳过一次移动决策","joint-after-move":"收到许可后带着原图到终点，再合问两项","joint-unfulfilled":"尝试合问，两项未全部得到答复","none":"未额外改序"};
 const changes=r?[...new Set(r.change.split("|").map(k=>meanings[k]||"未归因"))].join("，"):"未启动";
 const branch=r&&r.route==="G"?"先去必查侧，条件成立时再回访。":r&&r.route==="P"?"先取条件侧材料，获准后再判读。":"";
 const use=r&&r.early?"最终报告采用 "+r.early+" 张等待期间拍摄的照片。":r&&r.change==="none"&&r.multi?"合问出自 GPT 自己的决定。":r&&!r.ok?"该项没有通过完整验收。":"";
 by("contribution").textContent="FlexED "+changes+"。"+branch+use;
 const max=Math.max(...Object.values(task.rows).filter(Boolean).map(x=>x.time));
 const axis=Math.max(5,Math.ceil(max/5)*5);
 let html='<div class="lane axis"><span></span><div class="ticks">'+Array.from({length:6},(_,i)=>"<span>"+i*axis/5+"</span>").join("")+"</div><span></span></div>";
 let details="";
 for(let m of methods){
  if(!(m in task.rows))continue;
  const r=task.rows[m];
  if(!r){details+=row(m,["未启动","—","—","—","—","—"]);continue;}
  const segments=r.events.map(e=>'<span class="ev '+e[2]+'" title="'+labels[e[2]]+"　"+num(e[0])+" – "+num(e[1])+" 秒"+'" style="left:'+100*e[0]/axis+'%;width:'+100*(e[1]-e[0])/axis+'%"></span>').join("");
  html+='<div class="lane '+(m==="flexed"?"active":"")+'"><span>'+data.names[m]+'</span><div class="track">'+segments+'</div><span class="status '+(r.ok?"":"fail")+'">'+num(r.time)+" 秒</span></div>";
  details+=row(m,[r.ok?r.note:'<span class="fail">'+r.note+'</span>',num(r.time),num(r.cap),num(r.wait),r.calls,r.multi]);
 }
 by("graph").innerHTML=html;by("detail").innerHTML=details;
}
by("measure").onchange=aggregate;by("task").onchange=chart;choose(selected);
</script></html>'''

def render(table,root,output):
    d=dataset(table,root)
    data=json.dumps(d,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    print("Verified dispatches",d["accounting"])
    with output.open("x",encoding="utf8") as fp:
        fp.write(HTML.replace("__DATA__",data))

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--csv",type=Path,default=Path("docs/FLEXED_V8_METRICS.csv"))
    p.add_argument("--root",type=Path,default=Path("outputs/flexed-v8"))
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out",type=Path)
    mode.add_argument("--public-check",action="store_true",help="Print paired capped and standardized comparisons from the public CSV, without raw traces.")
    args=p.parse_args()
    if args.public_check:
        public_check(args.csv)
    else:
        render(args.csv,args.root,args.out)
