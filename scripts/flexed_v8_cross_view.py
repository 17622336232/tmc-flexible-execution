"""Offline comparison from signed cross-task trials. Keep generated HTML private."""
from argparse import ArgumentParser
from base64 import b64encode
from html import escape
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data

NAMES={"srdrone":"SRDrone","typefly":"TypeFly","original":"原版 GPT","flexed":"FlexED"}
TITLES={"row-cross01":"仓库盘点","row-cross02":"校园通道","row-cross03":"并列最少","row-cross04":"并列最多",
        "row-cross05":"校园禁停位","row-cross06":"按颜色找货",
        "row-cross07":"全仓盘点","row-cross08":"校园找车","row-cross09":"核对订单",
        "row-cross10":"指定通道","row-cross11":"指定货位",
        "row-cross12":"指定货位","row-cross13":"指定通道复核",
        "row-cross14":"全排通道查堵","row-cross15":"指定货位查单",
        "row-cross16":"超过两箱","row-cross17":"只报畅通",
        "row-cross18":"按订单查缺货","row-cross19":"按订单查超量",
        "row-cross20":"校园禁停与车色","row-cross21":"查指定货位订单",
        "row-cross22":"畅通后查挂架","row-cross23":"货位数量门槛",
        "row-cross24":"查指定通道","row-cross25":"最多并列再查号",
        "row-cross26":"整排查堵","row-cross27":"订单不符核查",
        "row-cross28":"整排查畅通","row-cross29":"最少并列复核",
        "row-cross30":"通行后查灭火器","row-cross31":"只报缺货",
        "row-cross32":"整排缺灭火器","row-cross33":"有灭火器且畅通","row-cross34":"查指定点的灭火器",
        "row-cross35":"校园 · 两个条件同时成立","row-cross36":"仓库 · 少于三箱再读号",
        "row-cross37":"仓库 · 最多的并列项都要","row-cross38":"校园 · 找指定点再核实"}

STYLE="""
*{box-sizing:border-box}
body{background:#f4f6f5;color:#142e39;margin:0;font:15px/1.58 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:0 auto;padding:35px 24px 60px}
small,.hint{color:#486572;font-size:13px}
h1{font-size:clamp(26px,4vw,37px);line-height:1.3;letter-spacing:-.7px;margin:9px 0}
h2{margin:4px 0;font-size:23px}
h3{font-size:15px;margin:14px 0 6px}
p{margin:6px 0 14px}
.top{color:#007c72;font-weight:700;letter-spacing:1.8px}
nav{display:flex;gap:10px;flex-wrap:wrap;margin:20px 0 24px}
nav a{background:#183d51;color:#fff;text-decoration:none;padding:9px 16px;border-radius:24px}
section{border:1px solid #d6e1df;background:white;margin:20px 0;padding:24px;border-radius:14px;scroll-margin-top:12px}
.legend{display:flex;gap:22px;padding:8px 0 12px;flex-wrap:wrap;font-size:13px}
.legend b{font-weight:500;display:inline-flex;align-items:center;gap:5px}
.legend i{width:12px;height:12px;border-radius:3px}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;min-width:710px}
th,td{padding:10px 7px;text-align:right;border-bottom:1px solid #e1e9e7}
td:nth-child(1),th:nth-child(1){text-align:left;font-weight:600}
th{color:#506574;font-weight:500;font-size:13px}
tr.focus{background:#edf8f6;color:#034f49}
td:nth-child(2){width:36%}
td:nth-child(3){font-weight:700}
.bar{height:18px;display:flex;margin:0;background:#eef1f2;border-radius:3px;overflow:hidden}
.b0{background:#17877e}.b1{background:#315b87}.b2{background:#a09077}
details{border-top:1px solid #e1e9e7;margin-top:6px}
summary{padding:10px 0;font-weight:650;cursor:pointer;color:#255471}
summary:hover,nav a:hover{color:#008274}nav a:hover{background:#d5eeee}
.pics{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:12px}
figure{margin:0;background:#f1f5f6;border:1px solid #dae2e4;border-radius:10px;overflow:hidden}
img{width:100%;display:block;aspect-ratio:16/9;object-fit:contain;background:#e3ebee}
figcaption{padding:10px 12px}
.early{color:#00695d;background:#e1f4ef}
span.bad{color:#9a3626}
small{display:block}
.times{width:100%;background:#eff3f4;height:23px;position:relative;margin:2px 0}
.times span{position:absolute;height:100%;overflow:hidden;color:white;font-size:12px;text-align:center}
.badge{padding:4px 9px;border-radius:20px;background:#e4efee;font-size:12px;float:right;color:#255c57}
.means td:nth-child(2),.matrix td:nth-child(2){width:auto}.matrix td:nth-child(3){font-weight:400}
.matrix td:nth-child(5),.matrix th:nth-child(5){font-weight:700;background:#eef8f5;color:#034f49}
.matrix tr:last-child td{font-weight:650;border:0}.matrix td:last-child,.matrix th:last-child{text-align:left;padding-left:22px}
.matrix a,.up{color:#255471;text-decoration:underline;text-underline-offset:3px}
.matrix td{padding:8px;font-size:14px}
.read{font-weight:520;color:#036b61}.record{background:#f2f7f8;color:#21475c;padding:10px 14px;border-left:3px solid #247185}
.up{display:block;margin-top:8px;font-size:13px}
.samples{margin-top:22px}
.samples>input{position:absolute;clip-path:inset(50%);height:1px;width:1px}
.samples>label{display:inline-block;padding:9px 14px;margin:0 7px 6px 0;border:1px solid #a8c3bf;
background:#fff;border-radius:9px;font-size:14px;color:#244650;cursor:pointer}
.samples>input:checked+label{background:#05665d;color:white;border-color:#05665d}
.samples>input:focus-visible+label{outline:3px solid #3376bc;outline-offset:2px}
.set{display:none}.set section{margin:6px 0 10px}
#ordinary:checked~.ordinary,#rewritten:checked~.rewritten,#full:checked~.full{display:block}
@media(max-width:680px){main{padding:20px 10px}section{padding:15px}.legend{gap:10px}}
"""


def title(row):
    f=row["facts"]
    if "reading" in f:
        r=f["reading"]
        parts=[r["asset_id"]]
        if "vehicle_present" in r:
            parts.extend(["黄线" if r["restricted"] else "白线","有车" if r["vehicle_present"] else "无车"])
        if "blocked" in r:
            parts.append("受阻" if r["blocked"] else "畅通")
        if "box_count" in r:
            parts.append(str(r["box_count"])+" 箱")
        if "order_count" in r:
            parts.append("订单 %d 箱"%r["order_count"])
        if "color" in r:
            parts.append({"red":"红色","blue":"蓝色","white":"白色"}.get(r["color"],r["color"]))
        if "possible" in r:
            parts.append("本图未排除" if r["possible"] else "本图可排除")
        else:
            parts.append("入选" if r["selected"] else "未入选")
        return escape(" · ".join(parts),quote=True)
    if "fixture" in f:
        return ("有灭火器" if f["fixture"]["extinguisher_present"] else "空挂架")+(
            " · 本图未排除" if f["fixture"]["possible"] else " · 本图可排除")
    if "box_count" in f:
        return str(f["box_count"])+" 箱"
    if "blocked" in f:
        return "受阻" if f["blocked"] else "畅通"
    if "extinguisher_present" in f:
        return "有灭火器" if f["extinguisher_present"] else "空挂架"
    return escape(str(f["asset_id"]))


def evidence(folder,meta,cap):
    g=read(folder/"grade.json")
    run=read(folder/"result.json")
    start=run["started"]
    offered={a["key"]:a for a in g["adopted"]}
    photos=[]
    receipts=lines(folder/"private/robot/scheduler.jsonl")
    for row in (run.get("report") or {}).get("records",[]) or []:
        if not isinstance(row,dict):
            continue
        site=row.get("object_id")
        if site not in g["evidence"]:
            # A delivered physical ID has the same proof as a station-based
            # record only when the grader linked this very attachment.
            linked=[k for k,v in g["evidence"].items() if v["source"]==row.get("evidence_image_id")]
            if len(linked)==1 and site==(row.get("facts",{}).get("reading") or {}).get("asset_id"):
                site=linked[0]
        proof=g["evidence"].get(site)
        if not proof or proof["source"]!=row["evidence_image_id"]:
            continue
        file=folder/"private/robot"/(proof["source"]+".jpg")
        if digest(file)!=read(folder/"masks.json")[proof["source"]]["sha256"]:
            raise ValueError("Source changed")
        jpg=b64encode(file.read_bytes()).decode("ascii")
        item=offered.get(site)
        earlier=item and item["exposure_before_return"]
        label=("等第 %d 问时拍摄"%item["step"] if earlier else "常规取证")
        accepted=next((e["call"] for e in receipts if e["event"]=="receipt" and e["call"]>=proof["call"]
                 and site in e.get("accepted",[]) and proof["source"] in e.get("source_ids",[])),None)
        note=f'第 {proof["call"]} 问有证据'
        if "indispensable" in g:
            note+=("，必需" if site in g["indispensable"] else "，有替代或辅助检查")
        if accepted and accepted!=proof["call"]:
            note+=f'，第 {accepted} 问入账'
        text=f'{site} · {title(row)}'
        photos.append((proof["camera"],f"""<figure><img loading="lazy" alt="{text}" src="data:image/jpeg;base64,{jpg}">
<figcaption class="{'early' if earlier else ''}"><strong>{text}</strong>
<small>{proof["camera"]-start:.2f} 秒 · {label} · {note}</small></figcaption></figure>"""))
    def track(events,role):
        body=[]
        for a,b,k,v in events:
            tag=str(v) if role==1 or k=="move" else "拍"
            tag="返" if tag.startswith("home-leg") else escape(tag)
            text=f"{tag}　{a-start:.2f} 至 {b-start:.2f} 秒"
            color=0 if role==1 else 2 if k=="photo" else 1
            label=tag if (b-a)/cap>=.022 else ""
            body.append(f'<span title="{text}" class="b{color}" style="left:{(a-start)/cap*100:.4f}%;width:{(b-a)/cap*100:.4f}%">{label}</span>')
        return '<div class="times">'+"".join(body)+"</div>"
    jobs,moves,_=clock_data(folder)
    status=stop_info(read(folder.parent/"registration.json")["config"],folder,meta)
    passed="通过" if g["strict"] else "未通过"
    reason={"failed-request":"模型请求曾失败。即使后来补齐结果，仍按原规则记为未通过。"}
    detail=" · ".join(escape(reason.get(v,v)) for v in g["failures"])
    t=NAMES[meta["method"]]
    extra=("" if t!="FlexED" else f'。提前拍下并交付 {meta["photographed_while_waiting"]} 张，主动推迟复核 {g["postponements"]} 次')
    calls=lines(folder/"private/robot/model_calls.jsonl")
    widths=[len(c["input"]["question_photos"]) for c in calls if c["input"].get("question_photos")]
    if widths:
        extra+="。独立判图 %d 次，依次看了 %s 张图"%(len(widths),"、".join(map(str,widths)))
    return f"""<details{' open' if t=='FlexED' else ''}><summary>{t}　{passed} · {g["delivered"]}/{g["required"]} 项 · 查看时间线和照片</summary>
{status}<p>{detail}</p><small>模型请求　数字代表第几问，包含与行动重叠的时间</small>{track(jobs,1)}
<small>移动和拍摄　S 为常规点，D 为近拍点，H 为起点，棕色短线表示拍摄</small>{track(moves,0)}
<p class="hint">实际行动与模型推理重叠 {g["overlap_s"]:.2f} 秒{extra}。时间线两行使用同一比例，悬停可查看起止时间。</p>
<div class="pics">{''.join(img for _,img in sorted(photos))}</div></details>"""


def behavior(row,folder):
    """Keep apparent success distinct from a verified change in behavior."""
    if not row["passed"]:
        if "failed-request" in row["errors"]:
            records=lines(folder/"private/robot/model_calls.jsonl")
            for n,entry in enumerate(records,1):
                error=entry.get("error") or {}
                if error.get("status")==503:
                    return f"第 {n} 问服务不可用（503），未交齐"
                if error.get("code")=="timeout":
                    return f"第 {n} 问超时，未通过"
            return "请求失败，未通过"
        if row["group"]=="row-cross10":
            return "编号规则冲突，未返航"
        return "未通过"
    events=lines(folder/"private/robot/scheduler.jsonl")
    actions=[]
    grant=next((e for e in events if e["event"]=="pair-delegation"),None)
    if grant:
        if grant["accepted"]:
            first="正面" if grant["order"][0].startswith("S") else "挂架"
            actions.append("GPT 首选先查"+first+("并合问" if grant["batch"] else "并逐问"))
            if any(e.get("changed") and e.get("stage")=="grouping" for e in events):
                actions.append("实际换了分组")
            if any(e["event"]=="pair-handback" for e in events):
                actions.append("中途交回普通控制")
            if not any(e["event"]=="advance" for e in events):
                actions.append("没有提前移动")
        else:
            actions.append("首答未通过委托检查，保留普通控制")
    n=sum(e["event"]=="commissioned-read" for e in events)
    if n:
        actions.append("按首答委托单独判图 %d 次"%n)
    if any(e["event"]=="search-overrun" for e in events):
        actions.append("已拍到目标，等待时多走一处")
    if row["adopted"]:
        actions.append("提前动作的证据交付 %d 张"%row["adopted"])
    if row["deferred"]:
        actions.append("推迟复核 %d 次"%row["deferred"])
    used=read(folder/"grade.json")["evidence"]
    actual={}
    for site,r in used.items():
        actual.setdefault(r["call"],set()).add(site)
    width=max((len(v) for v in actual.values()),default=0)
    if width>1:
        actions.append("同一问核对 %d 处"%width)
    if any(e["event"] in ("authorized-home-submit","standing-finish") for e in events):
        actions.append("返航即提交")
    if actions:
        return "，".join(actions)
    if not any(e["event"]=="work-update" and e.get("scope") for e in events):
        return "无明确委托，按原动作"
    return "未观察到上述改序"


def overview(groups):
    """One denominator for all attempts and another for shared completions."""
    rows=[]
    for key in groups:
        data={m:read(BASE/key/m/"grade.json") for m in NAMES}
        rows.append(data)
    shared=[r for r in rows if all(x["strict"] for x in r.values())]
    values=[]
    for m,t in NAMES.items():
        success=sum(r[m]["strict"] for r in rows)
        restricted=sum(r[m]["restricted_s"] for r in rows)/len(rows)
        parts=[(f'{sum(r[m][key] for r in shared)/len(shared):.2f}' if shared else "—")
               for key in ("elapsed_s","wait_s","sends")]
        values.append(f'<tr class="{"focus" if m=="flexed" else ""}"><td>{t}</td><td>{success}/{len(rows)}</td>'
                      f'<td>{restricted:.2f}</td><td>{parts[0]}</td><td>{parts[1]}</td><td>{parts[2]}</td></tr>')
    return f"""<section><h2>同一批任务，四种方法</h2>
<p>前两项统计所选 {len(rows)} 组，失败按 720 秒计。后三项只统计四方都通过的 {len(shared)} 组。</p>
<div class="scroll"><table class="means"><tr><th>方法</th><th>通过</th><th>含失败均时（秒）</th>
<th>完成（秒）</th><th>净等待（秒）</th><th>请求（次）</th></tr>{''.join(values)}</table></div>
<small>开发期间有版本变化。使用相同的基础模型和每组相同的任务条件。耗时已含实际计算和错误处理。</small></section>"""


def populations(groups):
    """Keep the unmodified instructions visible, separate from condition rewrites."""
    tasks={k:read(BASE/k/"registration.json")["config"]["transfer"] for k in groups}
    raw=[k for k,t in tasks.items() if t.get("mode") in ("survey","paired")]
    variants=[k for k in groups if k not in raw]
    if not raw or not variants:
        return overview(groups)
    types=len({tasks[k]["family"] for k in raw})
    def panel(tag,title,subset):
        return (f'<input type="radio" name="sample" id="{tag}"'+(" checked" if tag=="ordinary" else "")+'>'
                f'<label for="{tag}">{title}　{len(subset)} 组</label>')
    options=[("ordinary","原任务库",raw),("rewritten","条件改写",variants),("full","全部",groups)]
    tabs="".join(panel(*z) for z in options)
    content="".join(f'<div class="set {tag}">{overview(ids)}</div>' for tag,_,ids in options)
    return (f'<div class="samples" role="group" aria-label="选择汇总范围">{tabs}{content}</div>'
            f'<small>原任务库覆盖 24 类中的 {types} 类。切换只影响上方汇总。下方保留全部任务和失败记录。</small>')


def limit_note(root,cfg,rows):
    """Only describe a timing bound when all of the observed work is available."""
    if cfg["transfer"].get("mode")!="survey" or not rows["flexed"]["passed"]:
        return ""
    from scripts.flexed_v8_cross import fixed_work_limit
    limit=fixed_work_limit(root/"flexed",cfg)
    return (f'<p class="hint">保留本趟路线、判读顺序、每次请求时长和返航条件，理想重叠下用时至少'
            f' {limit["lower_s"]:.2f} 秒。仅靠调整并行时机最多还能省 {limit["room_s"]:.2f} 秒。'
            '该下界只适用于本次 FlexED 的工作量。</p>')


def by_requirement(groups):
    from statistics import mean
    buckets={}
    for key in groups:
        t=read(BASE/key/"registration.json")["config"]["transfer"]
        goal=("找到即停" if t.get("scope")=="one" else "双视角整排筛选" if t.get("mode")=="paired" else "查完整排" if t.get("mode")=="survey"
              else "全排比较后复核" if t["condition"]["op"].startswith("all_") else "单点条件复核")
        buckets.setdefault(goal,[]).append({name:read(BASE/key/name/"grade.json") for name in NAMES})
    if len(buckets)<2:
        return ""
    body=[]
    for label,rows in buckets.items():
        common=[r for r in rows if all(v["strict"] for v in r.values())]
        nums="".join("<td>"+(f'{mean(r[k]["elapsed_s"] for r in common):.2f}' if common else "—")+"</td>" for k in NAMES)
        taken=sum(len(r["flexed"]["adopted"]) for r in rows if r["flexed"]["strict"])
        body.append(f'<tr><td>{label}</td><td>{len(common)}/{len(rows)}</td>{nums}<td>{taken}</td></tr>')
    labels="".join(f"<th>{v}</th>" for v in NAMES.values())
    return f"""<section><h2>换一种要求，结果怎样？</h2>
<p>各列是四方都通过的相同任务平均用时（秒）。最后一列把 FlexED 所有成功任务中提前到达并交付的照片单列。</p>
<div class="scroll"><table class="means"><tr><th>任务要求</th><th>同过 / 组数</th>{labels}<th>采用照片</th></tr>
{''.join(body)}</table></div><small>横线表示没有四方都通过的任务。采用的照片有证据链，用时差仍可能来自不同路线或服务波动。</small></section>"""


def matrix(groups):
    content=[]
    passed={k:0 for k in NAMES}
    for key in groups:
        root=BASE/key
        cfg=read(root/"registration.json")["config"]
        cells=[]
        for k in NAMES:
            row=audit(root/k,cfg)
            passed[k]+=int(row["passed"])
            cell=f'{row["elapsed_s"]:.2f} · {row["dispatched"]}'
            if not row["passed"]:
                cell='<span class="bad">失败 · %d</span>'%row["dispatched"]
            cells.append("<td>"+cell+"</td>")
            if k=="flexed":
                description=behavior(row,root/k)
        scope=cfg["transfer"]
        goal=("找到即停" if scope.get("scope")=="one" else "双视角整排筛选" if scope.get("mode")=="paired" else "查完整排" if scope.get("mode")=="survey"
              else "全排比较后复核" if scope["condition"]["op"].startswith("all_") else "单点条件复核")
        content.append(f'<tr><td><a href="#{key}">{TITLES[key]}</a><small>{goal}</small></td>{"".join(cells)}<td>{description}</td></tr>')
    labels="".join("<th>"+v+"</th>" for v in NAMES.values())
    totals="".join(f"<td>{v}/{len(groups)}</td>" for v in passed.values())
    return f"""<section id="overview"><h2>完整任务一览</h2>
<p class="hint">每格为实际秒数 · 模型请求数。未通过的任务标明失败及请求数，实耗和计分时间在各任务下单列。</p>
<div class="scroll"><table class="matrix"><tr><th>任务</th>{labels}<th>FlexED 实际做了什么</th></tr>
{''.join(content)}<tr><td>严格通过</td>{totals}<td>每个位置只跑一趟</td></tr></table></div>
<p class="hint">各组为不同阶段的开发数据。首张实拍、行动、模型判断和返航全部计时。点任务名可核对每方的行动和照片。</p></section>"""


def stop_info(cfg,folder,row):
    """Show what a real early stop did independently of whether it was fast."""
    if "execution_scope" in cfg:
        from scripts.flexed_v8_timing_report import detail
        info=detail(int(cfg["id"][-2:]),row["method"])
        route=" → ".join(escape(k) for k in info["route"].split())
        text=(f'实际路线　{route}。首答后，专门判图 {info["readers"]} 次，普通控制或重规划 {info["controllers"]} 次。'
              f'已核验的交付证据 {info["full_report_rows"]} 条。')
        if info["extra_clarifications"]:
            text+="含一次原图漏答补核。"
        if row["method"]=="flexed":
            text+=(f'在途判断 {info["pending_jobs"]} 问，其中有历史可比且可执行的 {info["supported_jobs"]} 问。'
                   f'让最终采用的证据与模型等待重叠 {info["exposure_overlap_s"]:.2f} 秒。')
        return '<p class="record">'+text+'</p>'
    if cfg["transfer"].get("mode")=="paired":
        grade=read(folder/"grade.json")
        route=" → ".join(escape(k) for k in grade["route"])
        user=read(folder/"result.json").get("findings",[])
        names="、".join(escape(r["asset_id"])+("（有）" if r["extinguisher_present"] else "（无）") for r in user)
        return (f'<p class="record">实际路线　{route}。通过证据核验的记录共 {grade["audit_rows"]} 项，'
                f'其中超出最低数量 {grade["secondary_rows"]} 项。'
                f'从实际提交内容中得到的清单为 {names or "空"}。有、无指灭火器。</p>')
    if cfg["transfer"].get("scope")!="one":
        return ""
    from scripts.flexed_v8_cross import search_path
    g=read(folder/"grade.json")
    start=read(folder/"result.json")["started"]
    data=search_path(row,g,*clock_data(folder)[:2],start)
    route=" → ".join(escape(k) for k in data["visits"]) or "未到达"
    if not row["passed"]:
        why=("有模型请求失败，后续已交齐并返航" if "failed-request" in row["errors"]
                and row["returned"] and row["required"]==row["delivered"] else "未形成有效交付")
        return f'<p class="record">检查顺序　{route}。{why}，按规定保留失败。</p>'
    more="、".join(escape(k) for k in data["onward_sites"])
    more=f'拍到目标后还去了 {more}。' if more else '拍到目标后没有再去别处取证。'
    return f"""<p class="record">检查顺序　{route}。第 {data["first_visit"]} 处给出了目标图。
目标图在 {data["photo_end_s"]:.2f} 秒拍好，{data["found_s"]:.2f} 秒确认。{more}
回程到交付又用了 {data["home_and_report_s"]:.2f} 秒。</p>"""


def filter_note(root,cfg):
    if not cfg["transfer"].get("first_turn_filter"):
        return ""
    from scripts.flexed_v8_cross import first_filter_checks
    info=first_filter_checks(root/"flexed",cfg)
    if info["boundary_ok"] is None:
        rule="首答没有提出可检查的筛选条件"
    elif not info["boundary_ok"]:
        rule="首答筛选条件未通过独立边界检查"
    else:
        terms=[]
        for field,op,value in info["proposed"]:
            label={"box_count":"箱数","blocked":"通道堵塞","restricted":"禁停线","vehicle_present":"有车辆"}[field]
            text={True:"是",False:"否"}[value] if type(value) is bool else str(value)
            if value=="order_count":
                text="该编号的订单箱数"
            terms.append(f"{label} {escape(op)} {escape(text)}")
        rule="首答提出“"+" 且 ".join(terms)+"”，已通过边界检查"
    suffix=("首答的委托已生效" if info["issued"] else "首答未形成有效的判图委托")
    return f'<p class="hint">{rule}。{suffix}。按委托结果续行 {info["continuations"]} 次，交回普通决策 {info["handoffs"]} 次。</p>'


def section(key):
    root=BASE/key
    cfg=read(root/"registration.json")["config"]
    rows={m:audit(root/m,cfg) for m in NAMES}
    cap=max(r["elapsed_s"] for r in rows.values())
    contents=[]
    for m,r in rows.items():
        bars=''.join(f'<i class="b{i}" style="width:{100*r[k]/cap:.4f}%"></i>' for i,k in enumerate(("wait_s","body_s","other_s")))
        contents.append(f"""<tr class="{'focus' if m=='flexed' else ''}"><td>{NAMES[m]}</td>
<td><div class="bar">{bars}</div></td><td>{r["elapsed_s"]:.2f}</td><td>{r["wait_s"]:.2f}</td>
<td>{r["dispatched"]}</td><td>{r["restricted_s"]:.2f}</td><td>{'通过' if r["passed"] else '<span class="bad">未通过</span>'}</td></tr>""")
    details="".join(evidence(root/m,rows[m],cap) for m in NAMES)
    count=sum(r["passed"] for r in rows.values())
    info=behavior(rows["flexed"],root/"flexed")
    return f"""<section id="{key}"><span class="badge">{count} / 4 趟通过</span>
<h2>{escape(TITLES[key])}</h2><p>{escape(cfg["instruction"])}</p>
<p class="record">FlexED　{info}</p>{filter_note(root,cfg)}
<div class="legend"><b><i class="b0"></i>净等待</b><b><i class="b1"></i>飞行与拍摄</b><b><i class="b2"></i>其他用时</b></div>
<div class="scroll"><table><tr><th>方法</th><th>本任务用时构成</th><th>实耗秒</th><th>等待秒</th><th>请求</th><th>受限秒</th><th>验收</th></tr>
{''.join(contents)}</table></div><p class="hint">按本组最长实际用时等比显示。所有方法各一趟。受限秒对未通过的任务计入规定上限 {cfg['deadline']} 秒。</p>
{limit_note(root,cfg,rows)}{details}<a class="up" href="#overview">回到完整任务一览 ↑</a></section>"""


def campus_page(out):
    """Local evidence removal controls. Include every archived multi-ID frame."""
    from scripts.flexed_v8_evidence_transfer import transfer_campus,proposals,view_state
    from scripts.flexed_v8_language import example
    if out.suffix!=".html" or BASE.resolve() not in out.resolve().parents:
        raise ValueError("Keep archived images local")
    attachments={}
    history=transfer_campus(attachments=attachments)
    rules=proposals()
    questions={"fire_and_access":"有灭火器，且通道畅通","fire_safety":"缺少灭火器"}
    cases=[]
    for row in history["old_max"]:
        for pic in sorted({v["hidden"] for v in row["removals"] if len(v["subjects"])>1}):
            observations=[v for v in row["rows"] if v[3]==pic]
            cases.append((observations,row,pic))
    if not cases:
        raise ValueError("Missing shared exposures")
    cases.sort(key=lambda x:-len(x[0]))
    content=[]
    for i,(observations,row,pic) in enumerate(cases,1):
        p=attachments[row["log"],pic]
        if digest(p)!=pic or p.suffix!=".jpg":
            raise ValueError("Different earlier picture")
        raw=b64encode(p.read_bytes()).decode("ascii")
        ids=sorted({r[0] for r in observations})
        roster=sorted({r[0] for r in row["rows"]})
        keep=[r for r in row["rows"] if r[3]!=pic]
        def facts(name):
            t=[]
            for obj,key,value,_ in observations:
                if name!=obj:
                    continue
                if key=="blocked":
                    t.append("通道被堵" if value else "通道畅通")
                elif key=="extinguisher_present":
                    t.append("有灭火器" if value else "没有灭火器")
            return "，".join(t)
        def panel(kind,photos):
            rule=rules[example(kind,0)[0]]
            z=view_state(rule,photos,roster)
            showing=photos is row["rows"]
            if not showing:
                older=row["results"][kind]
                changed=sorted(set(z["waiting"])-set(older["waiting"]))
                expected,=[v["reopened"] for v in row["removals"] if v["task"]==kind and v["hidden"]==pic]
                if changed!=expected:
                    raise ValueError("Evidence intervention differs")
            cells=[]
            for name in ids:
                if name in z["waiting"]:
                    status,css="待查","unseen"
                elif name in z["positive"]:
                    status,css="列入报告","yes"
                else:
                    status,css="排除","no"
                explanation=facts(name) if showing else "这张照片的读数已移除"
                cells.append(f'<div class="which"><b>{escape(name)}</b><span class="{css}">{status}</span>'
                             f'<small>{explanation}</small></div>')
            return "".join(cells)
        def question(kind,label):
            return (f'<div class="case"><h3>{label}</h3><div class="in">{panel(kind,row["rows"])}</div>'
                    f'<div class="gone">{panel(kind,keep)}</div></div>')
        boxes="".join(question(k,t) for k,t in questions.items())
        content.append(f"""<section><div class="top">共享照片 {i:02d}　/　{len(observations)} 条已核对读数</div>
<h2>{escape(" 和 ".join(ids))}</h2>
<input class="toggle" id="omit{i}" type="checkbox"><label for="omit{i}">暂时拿走这张照片</label>
<div class="pair"><figure><img class="in" alt="此前校园模拟巡查现场" src="data:image/jpeg;base64,{raw}">
<div class="gone placeholder">这张图和它支持的全部读数均已移除</div></figure>
<div class="claims">{boxes}</div></div>
<small>只列出图中已有真实读数的对象。其余照片保留，缺失的字段仍然未知。未据此确认整排检查完成。</small></section>""")
    markup=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>FlexED · 证据复用检查</title><style>{STYLE}
main{{max-width:1100px}}section{{position:relative}}figure{{aspect-ratio:16/9;background:#e9efef}}
.pair{{display:grid;grid-template-columns:1.13fr 1fr;gap:20px;align-items:center;margin:15px 0}}
.claims{{display:grid;gap:14px}}.case{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}}
.case h3{{grid-column:span 2;margin:0}}.case .in,.case .gone{{grid-column:span 2;grid-template-columns:1fr 1fr;gap:7px}}
.case .in{{display:grid}}.which{{padding:10px;background:#f2f6f6;border-radius:6px}}.which span{{float:right;font-weight:650;font-size:14px}}
.which small{{margin-top:7px}}.yes{{color:#006850}}.no{{color:#526676}}.unseen{{color:#945116}}
.gone,.toggle:checked~.pair .in{{display:none}}.toggle:checked~.pair .gone{{display:grid}}
.placeholder{{place-items:center;height:100%;color:#46616c}}.toggle{{accent-color:#087568;width:17px;height:17px;vertical-align:middle}}
label{{cursor:pointer;color:#17566a}}.toggle:checked+label{{color:#934412}}
@media(max-width:850px){{.pair{{grid-template-columns:1fr}}.which span{{display:block;float:none}}}}
</style><body><main><div class="top">FLEXED　/　证据复用　·　离线检查</div>
<h1>同一张照片，换个任务还够用吗？</h1>
<p>对照图旁的两个问题。勾选“暂时拿走这张照片”，看哪些点需要重新核查。取消勾选即可恢复。</p>
<small>从 16 趟旧版校园开发记录中提取全部 {len(cases)} 张有多个编号读数的照片，按读数数量排序。只复用核验过的文字和图像关联，不补读画面。旧版 max 的观察与 medium 的条件分开保存。结果只用于检查证据。</small>
{''.join(content)}</main></body></html>"""
    with out.open("x") as f:
        f.write(markup)
    print(out,len(cases))


def continuation(groups):
    """Show the source of the order decision separately from actual use."""
    from scripts.flexed_v8_cohort_report import cohort
    rows=cohort([int(k[-2:]) for k in groups])
    body=[]
    def cell(r):
        if r["first_plan"]=="whole":
            label="首答合问"
        elif r["first_plan"]=="stop":
            label="命中就停"
        elif r["first_plan"]=="absent":
            label="无有效程序"
        else:
            label="其他程序"
        if r["whole_adopted"]:
            label+=" · 采用四图"
        elif r["whole_request"].startswith("whole_"):
            label+=" · 未全用"
        return label
    for key in groups:
        v={r["method"]:r for r in rows if r["group"]==key}
        a=v["flexed"]
        plan={"together":"整排合问","each":"逐处问","invalid":"格式未识别",
              "unspecified":"未提供" if a["task_scope"]=="all" else "不适用"}[a["first_plan"]]
        q={"changed":"改了顺序","kept":"保持首选","not_compared":"未作双向比价"}[a["selection"]]
        if a.get("delegation")=="conditional":
            q="遵循首选" if a["stage_reads"] else "未走到判读"
        if a["selection"]!="not_compared" and not a["choice_reached"]:
            q+=" · 未走到判读"
        delivery="四图采用" if a["whole_adopted"] else ("逐处判读" if a.get("first_read_width")==1 else "其余执行")
        if a.get("stage_returned") or a.get("camera_returned"):
            delivery+=" · 交回 GPT"
        if not a["passed"]:
            delivery="未通过"
        body.append(f'<tr><td><a href="#{key}">{escape(TITLES[key])}</a></td>'
            f'<td>{cell(v["srdrone"])}</td><td>{cell(v["typefly"])}</td>'
            f'<td>{plan}</td><td>{q}</td><td>{delivery}</td></tr>')
    return f"""<section><h2>是哪一步选了这条路？</h2>
<p>前两列核对原始程序与报告。后三列分开看 FlexED 收到的首选、调度器的决定和实际交付。</p>
<div class="scroll"><table class="means"><tr><th>任务</th><th>SRDrone</th><th>TypeFly</th>
<th>GPT 给出的首选</th><th>FlexED 比价</th><th>实际结果</th></tr>{''.join(body)}</table></div>
<small>只有独立巡查可一次交齐并取得完整授权才识别为双向比价。条件复核中的委托可按原计划执行，提前移动另看实际轨迹与材料。读图之后的核验和交付也计时。</small></section>"""


def render(groups,out):
    if (out.suffix!=".html" or BASE.resolve() not in out.resolve().parents or not groups
            or len(set(groups))!=len(groups) or not set(groups)<=set(TITLES)):
        raise ValueError("Keep original photos in the private results area")
    nav="".join(f'<a href="#{k}">{v}</a>' for k,v in TITLES.items() if k in groups)
    parts="".join(section(k) for k in groups)
    revisions={read(BASE/k/"registration.json")["config"].get("cohort") for k in groups}
    matched=len(revisions)==1 and revisions<={"role-and-continuation-01","separate-authority-01"}
    attribution=continuation(groups) if matched else ""
    matched=matched or revisions in ({"two-source-01"},{"task-constraints-01"})
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>FlexED · 完整任务对照</title><style>{STYLE}</style><body><main>
<div class="top">FLEXED　/　跨任务开发验证</div>
<h1>等待判断时，机器人做了哪些有用的事？</h1>
<p>同一任务四种做法，从接令计时到返航交付。展开各方法，核对实际采用的照片和它对应的那一次判断。</p>
<small>GPT-6.1 Terra medium　·　CPU 仿真飞行　·　SRDrone 与 TypeFly 为平台适配　·　仅本地查看</small>
{populations(groups)}{attribution}{by_requirement(groups)}<nav>{nav}</nav>{matrix(groups)}{parts}<p class="hint">只列已核验的交付证据。净等待扣除了与物理动作重叠的部分。仅用开发数据检验执行能力，各组可能有接口版本差异，不能据此推断总体胜率。</p>
</main></body></html>"""
    if matched:
        page=page.replace("开发期间有版本变化。","所有任务使用同一执行版本。").replace(
            "各组为不同阶段的开发数据。","各组为同版开发数据。").replace(
            "各组可能有接口版本差异，","每项仅一个新布局，")
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open("x") as f:
        f.write(page)
    print(out,len(groups),page.count("<figure>"))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--campus",action="store_true",help="Interactive removal of each archived shared campus photo")
    ap.add_argument("groups",nargs="*")
    args=ap.parse_args()
    if args.campus and not args.groups:
        campus_page(args.out)
    elif args.groups and not args.campus:
        render(args.groups,args.out)
    else:
        ap.error("Choose the photo intervention or the named groups")
