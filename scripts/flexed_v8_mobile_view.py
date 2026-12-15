"""Self-contained private browser report from verified, sealed flight logs.

Run locally. No model calls and no network. Never publish the generated
HTML, since it contains the original simulator JPEGs.
"""
from argparse import ArgumentParser
from base64 import b64encode
import json
from pathlib import Path
import re

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import audit,clock_data,BASE

NAMES={"prior-pricing":"第 7 组估价","without-approach":"原估价","fixed-separate":"固定分读","priority-first":"建议近拍优先","stationary-first":"首组原位等候","nearest-release":"获准后就近","without-many-order":"保持多项原序","original":"原版 GPT","common":"关闭调度的 GPT","typefly":"TypeFly 适配","srdrone":"SRDrone 适配",
       "prefetch":"强预取","without-history":"固定延后","without-defer":"关闭延后",
       "without-early":"关闭提前行动","without-merge":"FlexED 逐问","without-transit":"关闭分段提前","without-detail-merge":"关闭编号合问",
       "without-survey-transit":"关闭末台等待期回查","marginal-survey":"不区分已确认状态",
       "without-sweep":"关闭前段成组调度","fixed-no-id-leg":"固定策略关闭读号期飞行",
       "without-joint-return":"关闭回查与合问联合选择","without-variable":"关闭可变分组","early-group":"尽早分组","without-ordered":"关闭分阶段计时","without-released-order":"关闭近拍重排","flexed":"FlexED"}
GROUPS={"row-dev01":"第 1 组 · 首次中断","row-dev02":"第 2 组 · 3 台","row-dev03":"第 3 组 · 3 台",
        "row-dev04":"第 4 组 · 6 台","row-dev05":"第 5 组 · 6 台","row-dev06":"第 6 组 · 6 台",
        "row-dev07":"第 7 组 · 6 台","row-dev08":"第 8 组 · 6 台","row-dev09":"第 9 组 · 6 台",
        "row-dev10":"第 10 组 · 6 台","row-dev11":"第 11 组 · 6 台","row-dev12":"第 12 组 · 6 台",
        "row-pressure01":"高负荷校准 1 · 单独报告","row-pressure02":"高负荷校准 2 · 单独报告",
        "row-pressure03":"四项近拍 · 压力 3","row-pressure04":"多项许可 · 压力 4",
        "row-pressure05":"六台都要读号 · 压力 5","row-pressure06":"第一段估价复测 · 压力 6",
        "row-pressure07":"六台中三台需要读号 · 第 7 组",
        "row-pressure08":"分阶段估价 · 第 8 组"}


def first_detail(body,due,dispatch,receipt,arrivals):
    """Count only a reached pose, including a move begun during the request."""
    for begin,end,kind,key in body:
        if kind!="move" or begin<dispatch or key not in due or (key,end) not in arrivals:
            continue
        stage="after" if begin>=receipt else "arrived" if end<=receipt else "flying"
        return key,stage
    return None,None


def record(root,cfg,blobs):
    summary=audit(root,cfg)
    run=read(root/"result.json")
    g=read(root/"grade.json")
    from scripts.flexed_v8_mobile_resume import completed_replan
    recovered=completed_replan(run,g,lines(root/"private/robot/model_calls.jsonl"),cfg["per_request"])
    raw=root/"private/flight"
    start=run["started"]
    q,b,unfinished=clock_data(root)
    def span(item):
        a,z,k,v=item
        return [round(a-start,4),round(z-start,4),k,v]
    pictures=[]
    archive=lines(raw/"flight.jsonl")
    facts={}
    if g["strict"] or recovered:
        for r in run["report"]["records"]:
            d=r["facts"]
            if "cracked" in d:
                label="有裂纹" if d["cracked"] else "未见裂纹"
            else:
                label=d["asset_id"]
                if not re.fullmatch("EQ-[0-9]{2}",label):
                    raise ValueError("Unexpected report text")
            facts[r["evidence_image_id"]]=label
    used={v["exposure"]:v for v in g["evidence"].values()}
    early={v["source"]:v for v in g["adopted"]}
    for event in lines(raw/"flight.jsonl"):
        if event["event"]!="camera_end":
            continue
        key=event["key"]
        exposure=event["name"]
        file=raw/(exposure+".jpg")
        h=digest(file)
        if h!=event["sha256"]:
            raise ValueError("Image changed")
        blobs.setdefault(h,b64encode(file.read_bytes()).decode("ascii"))
        bound=used.get(exposure,{})
        source=bound.get("source","")
        pictures.append(dict(site=key,hh=h,at=round(event["t"]-start,3),label=facts.get(source),
            judged=round(bound["returned"]-start,3) if bound else None,
            call=bound.get("call"),advanced=source in early,within=early.get(source,{}).get("exposure_before_return",False)))
    comments={}
    timeline=lines(root/"private/robot/scheduler.jsonl")
    reserves={e["exposure"] for e in timeline if e["event"] in ("sweep-spare","retain-before-departure")}
    arrivals={(e["key"],e["t"]) for e in archive if e["event"]=="move_end"}
    for item in pictures:
        item["spare"]=any(e["event"]=="camera_end" and e["name"] in reserves and
                e["sha256"]==item["hh"] and abs(e["t"]-start-item["at"])<.00051 for e in archive)
    phase_marks={}
    approvals=[]
    normalized=lines(root/"private/robot/model_calls.jsonl")
    connection_timeout=False
    for z in normalized:
        if "service_phase_seconds" in z:
            from scripts.flexed_v8_service_phases import connection
            c=connection(z,z["return_monotonic_seconds"]-z["dispatched_monotonic_seconds"])
            stalled=bool(c and c["last"]=="connecting" and (z.get("error") or {}).get("code")=="timeout")
            connection_timeout=connection_timeout or stalled
            phase_marks[z["logical_job_attempt"]]=dict(first=z["service_phase_seconds"].get("first_text"),
                  connecting=stalled,
                  headers=z["service_phase_seconds"].get("headers"),failed=bool(z.get("error")))
    accepted=set()
    authority=False
    reconsidered=0
    changed=0
    for e in timeline:
        if e["event"]=="receipt":
            accepted.update(e["accepted"])
        if e["event"]=="work-update":
            authority|=bool(e.get("on_owed"))
        if e["event"]=="arrival-choice":
            reconsidered+=1
        if e["event"]=="postponed" and e.get("reason") in ("older-released-detail","newly-released-packet","confirmed-forward-sweep","whole-return"):
            changed+=1
        step=e.get("step")
        if e["event"]=="selection":
            cause=e.get("why","")
            if cause.startswith("joint-requests"):
                comments[step]="剩余请求次数不足以覆盖所有可能的补查"
            elif cause.startswith("joint-window"):
                comments[step]="剩余时间不足以覆盖所有可能的补查"
            elif cause=="no-next-job":
                comments[step]="当前没有其它可提前进行的工作"
            elif cause=="preserve":
                comments[step]="按现有时长估计，先等待更稳妥"
            elif cause=="no-support":
                comments[step]="同类历史记录不足"
            elif cause=="calculation-limit":
                comments[step]="本地比较耗尽预算"
        elif e["event"]=="advance":
            comments[step]="等待时先前往 "+e["site"]
        elif e["event"]=="advance-followup":
            comments[step]=comments.get(step,"等待中")+"，接着前往 "+e["site"]
        elif e["event"]=="survey-transfer-continued":
            comments[step]="等最后一台的判断时先去 "+e["via"]+"，回包后继续查 "+e["target"]
        elif e["event"]=="survey-transfer-restore":
            comments[step]="回包改变了下一步，已退回 "+e["at"]
        elif e["event"]=="attached-scan" and e.get("why")=="bound":
            comments[step]="核对已取得的两个编号近拍，在本问明确标记两项"
        elif e["event"]=="selection" and e.get("why")=="await-attached-fields":
            comments[step]="本问已附两份获准近拍，等答复后再决定是否补查"
        elif e["event"]=="intervening-adopt":
            comments[step]="等 "+e["origin"]+" 的回包时先查已获许可的 "+e["site"]+"，保留其余读号"
        elif e["event"]=="intervening-restored":
            comments[step]="回包要求变化或未取得证据，已恢复 "+e["origin"]
        elif e["event"]=="sweep-cancel":
            comments[step]="收到新指令或余量变化，结束预排的后续动作"
        elif e["event"] in ("single-release","authorized-release"):
            comments[step]="确认裂纹后按已有计划接续近拍"
        elif e["event"]=="postponed":
            comments[step]="保留近拍义务，先处理已到达工位"
    missing=[k[8:] for k in g["failures"] if k.startswith("missing:")]
    summary_loss=bool(missing and all(k in accepted for k in missing) and g["return_home"])
    unsupported=any(v.startswith("unsupported:") for v in g["failures"])
    requested={v["step"] for v in timeline if v["event"] in ("paired-input","detail-input") or
               v["event"]=="attached-scan" and v.get("why")=="bound"}
    credited={}
    for field,proof in g["evidence"].items():
        credited.setdefault(proof["call"],[]).append(field)
    joint=[]
    for i,fields in sorted(credited.items()):
        if len(fields)>1:
            joint.append(dict(step=i,fields=fields,issued=i in requested))
    switches=[]
    partial=[]
    for v in timeline:
        if v["event"] in ("survey-choice","detail-choice") and v.get("value",{}).get("gain_s") is not None:
            switches.append(dict(step=v["step"],site=v["at"],target=v["target"],
                gain=v["value"]["gain_s"],choice=v["selected"],reason=v["why"],
                pattern=v["value"].get("widths")))
        if v["event"] in ("transit-continued","common-route-continued"):
            comments[v["step"]]="先途经 "+v["via"]+"，得到回执后继续前往 "+v["target"]
            a,z,_,i=next(r for r in q if r[3]==v["step"])
            amount=sum(max(0.,min(e,z)-max(s,a)) for s,e,k,n in b if k=="move" and n=="via-"+v["via"])
            partial.append(dict(step=i,via=v["via"],target=v["target"],seconds=amount))
    bundled=len(requested)
    name=NAMES[g["method"]]
    if g["method"]=="without-history" and cfg["policy"].get("flexible_width"):
        name="固定少问"
    go_home=sum(end-begin for begin,end,mode,k in b if mode=="move" and (k=="H" or k.startswith("home-leg-")))
    revised=[v for v in timeline if v["event"]=="released-order" and v["selected"]!=v["suggested"]]
    revised.extend(v for v in timeline if v["event"]=="remaining-order-arrived")
    tail={v["step"]:v for v in timeline if v["event"] in ("remaining-order-arrived",
        "remaining-order-restored","remaining-order-declined")}
    checkpoints=[]
    for v in timeline:
        event=v["event"]
        if event=="advance" and v["site"].startswith("D"):
            near=v["site"]
            shell="S"+near[1:]
            proof=g["evidence"].get(shell)
            credited=any(item["key"]==near and item["step"]==v["step"] for item in g["adopted"])
            if not credited or not proof or proof["returned"]>=v["t"]:
                continue
            desc="第 "+near[1:]+" 台在 "+format(proof["returned"]-start,".2f")+" 秒确认有裂纹，等第 "+str(v["step"])+" 问时已出发近拍"
        elif event=="packet-stage-landed":
            desc="末组等回包时，先到 "+v["via"]+" 正面"
        elif event=="packet-stage-continued":
            desc="收到回包，继续执行 "+v["target"]+" 近拍"
        elif event in ("packet-stage-redirect","packet-stage-reordered"):
            desc="收到回包后，在 "+v["via"]+" 改去 "+v["requested"]
        elif event=="packet-stage-restored":
            desc="现场条件变化，已退回 "+v["at"]
        elif event=="id-leg-continued":
            desc="等待两项编号时已飞到 "+v["via"]+"，回包确认继续查 "+v["target"]
        elif event=="id-leg-cancelled":
            desc="出发前情况改变，未执行到 "+v["via"]+" 的预约"
        elif event=="id-leg-restored":
            desc="两项尚未全部确认或指令改变，已复位到 "+v["origin"]
        elif event=="detail-partner-change":
            desc="现场复查后，更换合问的另一台为 "+v["selected"]
        elif event=="selection" and v.get("why")=="already-shown-unresolved":
            desc=v["pending_source"]["site"]+" 近照已附，暂缓重复拍照，保留补查"
        elif event=="common-route-continued":
            desc="核对本次答复后经 "+v["via"]+" 继续去 "+v["target"]
        elif event=="common-route-start":
            desc="各目标都经过 "+v["via"]+"，先飞这一段，不拍照"
        elif event=="common-route-restored":
            desc="未获准续行，返回 "+v["origin"]
        elif event=="detail-route-start":
            desc="首张近照暂不发问，经 "+v["via"]+" 前往 "+v["target"]
        elif event=="detail-route-restored":
            desc="中转后放弃合问，已回到 "+v["origin"]+" 重拍"
        elif event=="detail-route-declined":
            desc="保留逐问，未确认合问授权或照片" if v["why"]=="no-authority-or-source" else "路径或预算不支持本次合问"
        elif event=="detail-route-saved":
            desc="已核实两张近照，准备合问 "+v["origin"]+" 和 "+v["site"]
        elif event=="detail-cancelled":
            desc="原拟合问，现场复核后保留逐问"
        elif event=="sweep-rejoin":
            desc="按指令优先读号后复查余项，保留 "+str(len(v["carried"]))+" 张正面照"
        elif event=="postponed":
            desc="保留 "+v["site"]+"，稍后再读号"
        elif event=="remaining-order-arrived":
            desc="已改序到达 "+v["site"]+"，原建议 "+v["original"]+" 仍需检查"
        elif event=="remaining-order-restored":
            desc="中转后已退回 "+v["at"]+"，继续原来的 "+v["original"]
        elif event=="released-order" and v["selected"]!=v["suggested"]:
            desc="已获许可，从 "+v["suggested"]+" 改为先查 "+v["selected"]
        else:
            continue
        checkpoints.append(dict(at=v["t"]-start,step=v["step"],text=desc))
    for receipt in timeline:
        if receipt["event"]!="receipt":
            continue
        due=receipt["remaining"]
        if len(due)<2 or not all(k.startswith("D") for k in due):
            continue
        step=receipt["call"]
        controller=normalized[step-1].get("output") or {}
        cmd=controller.get("action") or {}
        goal=cmd.get("goal")
        if cmd.get("type")!="move" or goal not in due:
            continue
        decision=next((v for v in timeline if v["event"] in ("released-order","landed-order","remaining-order") and
                       v.get("step")==step),None)
        if len(due)>2 and not (decision and decision.get("expanded")):
            continue
        response=normalized[step-1]
        dest,stage=first_detail(b,due,response["dispatched_monotonic_seconds"],
                                response["return_monotonic_seconds"],arrivals)
        if cmd.get("immediate") is True:
            desc="要求立即执行，保留命令"
        elif decision:
            chosen=decision.get("selected")
            desc=("已授权改序" if chosen and chosen!=goal else "比较后保留建议")
            if decision.get("why")=="aligned":
                desc="原建议已是最近的一台，没有改序"
            elif decision.get("nearest")==chosen:
                desc+="，与就近相同"
            price=(decision.get("price") or {}).get("gain_s")
            if price is not None and decision.get("expanded"):
                desc+="，当时估计改序会"+("省" if price>=0 else "多用")+("%.2f 秒"%abs(price))
            if decision["event"]=="remaining-order" and chosen!=goal:
                event=tail.get(step,{}).get("event")
                if event!="remaining-order-arrived":
                    desc="已恢复原方案" if event=="remaining-order-restored" else "未确认改序到站"
        elif g["method"]=="without-released-order":
            desc="本趟关闭读号重排"
        else:
            desc="没有新的顺序决定"
        if stage=="arrived":
            desc="答复返回时已先到第 "+dest[1:]+" 台"
        elif stage=="flying":
            desc="答复返回时已在飞往第 "+dest[1:]+" 台"
        approvals.append(dict(time=response["return_monotonic_seconds"]-start,count=len(due),call=step,asked=goal,
               executed=dest,text=desc,stage=stage,
               bound=bool(g["strict"] and dest in g["evidence"] and g["evidence"][dest]["call"]>step)))
    # Use full-precision times for the conditional clock control.
    from scripts.flexed_v8_clock_range import segment,blocked
    prices=[]
    if g["strict"]:
        prices=[segment(a,z,b,g["method"]=="typefly") for a,z,_,_ in q]
        if abs(g["elapsed_s"]-g["wait_s"]+sum(blocked(e,6.) for e in prices)-summary["fixed_6s"])>1e-5:
            raise ValueError("Mismatched illustration cost")
    # Count final accepted front judgments per request. Context, extra
    # shutters and repeated questions with no new evidence do not count.
    fronts={}
    for k,item in g["evidence"].items():
        if k.startswith("S"):
            fronts[item["call"]]=fronts.get(item["call"],0)+1
    if g["strict"] and sum(fronts.values())!=cfg["count"]:
        raise ValueError("Incomplete front coverage")
    return dict(name=name,key=g["method"],pass_ok=g["strict"],seconds=g["elapsed_s"],approvals=approvals,
                widths=[fronts[j] for j in sorted(fronts)],
                prices=prices,
                other=summary["other_s"],home_s=go_home,order_updates=len(revised),
                reserves=len(reserves),reserve_used=len(reserves.intersection(used)),partial=partial,combined=bundled,pair_option=bool(cfg["policy"].get("pair_survey")),joint=joint,switches=switches,
                observed=len(accepted),granted=authority,reconsidered=reconsidered,changed=changed,
                permission=cfg["policy"].get("reconsider_owed",False),
                comments=comments,checkpoints=checkpoints,advance_count=g["advances"],phase_marks=phase_marks,
                cost=g["restricted_s"],wait=g["wait_s"],calls=g["sends"],shared=g["overlap_s"],
                service=g["service_s"],body=g["physical_s"],sim=summary["fixed_6s"],compute=summary["decision_ms"],
                delivered=g["delivered"],required=g["required"],back=g["return_home"],
                recovered_call=recovered,
                reason="超时后补齐，严格未过" if recovered else
                "建立连接超时" if connection_timeout else
                "请求超时" if "timeout" in g["failures"] else
                "模型连接中断" if "network_error" in g["failures"] else
                "已用完本趟请求" if "ModelAttemptLimitExceeded" in g["failures"] else
                "工位状态与实测位置不一致" if cfg["id"]=="row-dev01" else
                "报告照片与判读不符" if summary_loss and unsupported else
                "判读已收到，报告漏项" if summary_loss else
                "未满足完整任务要求" if not g["strict"] else "",
                route=summary["route"].split(),advanced=len(g["adopted"]),photos=pictures,
                model=list(map(span,q)),motion=list(map(span,b)))


def collect(groups):
    pages=[]
    blobs={}
    for name in groups:
        root=BASE/name
        cfg=read(root/"registration.json")["config"]
        items=[]
        if set(cfg["order"])-set(NAMES):
            raise ValueError("Cannot silently omit a registered method")
        for arm in NAMES:
            folder=root/arm
            if arm not in cfg["order"] or not folder.exists():
                continue
            if not (folder/"digests.json").exists():
                raise ValueError("A running trial cannot be shown as complete")
            items.append(record(folder,cfg,blobs))
        if not items:
            raise ValueError("No completed runs")
        pages.append(dict(id=name,title=GROUPS.get(name,("第 "+name[-2:]+" 组 · "+str(cfg["count"])+" 台" if name.startswith("row-dev") else name)),count=cfg["count"],limit=cfg["deadline"],
                          registered=len(cfg["order"]),runs=items))
    return dict(pages=pages,images=blobs)


HTML="""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<title>FlexED · 整排设备巡检</title>
<style>
:root{--bg:#f0f3f5;--ink:#142f37;--muted:#526975;--line:#d8e2e6;--card:#fff;--teal:#08796e;--sky:#336a96;--sand:#b25521;--tint:#e6f5f1}
*{box-sizing:border-box}html{font:15px/1.55 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums;color:var(--ink);background:var(--bg)}
body{margin:0}main{width:min(1190px,100%);padding:20px 26px 32px;margin:auto}header,.hgroup,.legend,.numbers,.strip,.controls{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header,.hgroup,.controls{justify-content:space-between}header{padding:5px 0 18px}h1,h2,p{margin:0}h1{font-size:26px;letter-spacing:.03em}h2{font-size:17px}
small,.small,.legend{font-size:13px;color:var(--muted)}button,select{font:inherit;cursor:pointer;color:inherit;border:1px solid var(--line);background:var(--card);border-radius:8px;padding:7px 14px}
button:hover,button:focus-visible,select:focus-visible{outline:2px solid var(--teal);outline-offset:1px}
#groups{gap:6px}#groups [aria-pressed=true]{color:white;background:var(--ink);border-color:var(--ink)}
.panel{background:var(--card);margin-bottom:14px;padding:15px 20px;border:1px solid var(--line);border-radius:13px}
.scroll{overflow-x:auto;padding:1px}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
td,th{padding:6px 11px;text-align:right;border-bottom:1px solid var(--line)}th{color:var(--muted);font-size:13px;font-weight:500}
td:first-child,th:first-child{text-align:left}tbody tr{cursor:pointer}tbody tr:last-child td{border-bottom:0}tbody tr.pick,tbody tr:hover{background:var(--tint)}
td button{padding:1px 0;background:transparent;border:0;font-weight:650}td button:focus-visible{outline-offset:0}td b{font-size:16px}td.bar{width:30%;min-width:165px}
.track{height:9px;border-radius:3px;background:var(--bg);display:flex;overflow:hidden}
.track span{display:block;height:100%}.duration{background:var(--sky)}.waiting{background:#d99a3b}.no{color:var(--sand);font-weight:600}.yes{color:var(--teal);font-weight:600}
.legend span:before{content:"";background:var(--c);display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
.hgroup{margin-bottom:8px}.memo{margin-top:8px;color:var(--muted);font-size:13px}
#handoff{background:#f5f8f9;border-left:3px solid var(--teal);margin:9px 0;padding:7px 12px;font-size:14px}
#handoff:empty{display:none}#choices{gap:7px}#choices button{font-size:13px;color:var(--ink);background:#f4f7f8;padding:4px 10px}
#choices button.attached{background:var(--tint);color:#066058}#choices:empty{display:none}
#summary{font-size:14px}.numbers{gap:17px;color:var(--muted);font-size:13px}.numbers b{font-size:19px;color:var(--ink);margin-right:5px}
#route{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin:9px 0 15px;font-size:13px}
.step{display:inline-block;background:#edf2f4;border-radius:6px;padding:3px 8px}.detail{background:#fbead8;color:#874221}
.lanes{position:relative;margin:20px 14px 12px 70px;--pos:0%;border-right:1px solid var(--line);border-left:1px solid var(--line)}
.lane{height:26px;position:relative;background:var(--bg);margin-bottom:6px}
.lane em{position:absolute;right:calc(100% + 14px);font-size:13px;font-style:normal;top:3px;color:var(--muted);white-space:nowrap}
.segment{position:absolute;top:0;height:100%;overflow:hidden;color:white;border-radius:3px;border:0;font-size:12px;padding:0 1px;white-space:nowrap;min-width:2px}
.segment:focus-visible,.segment:hover{z-index:3}.model{background:var(--teal)}.move{background:var(--sky)}.photo{background:#be6a1a}
.pos{position:absolute;height:calc(100% + 10px);left:var(--pos);top:-5px;width:2px;background:#233a45;pointer-events:none;z-index:2}
.ruler{height:16px;position:relative;margin:-7px 14px 7px 70px}.ruler span{position:absolute;transform:translateX(-50%);font-size:12px;color:var(--muted)}
.controls{flex-wrap:nowrap;margin:6px 0}#scrub{min-width:40px;flex:auto;accent-color:var(--teal)}
#stamp{font-weight:600;min-width:72px;text-align:right}#play{font-size:13px;min-width:78px}
#activity{font-size:14px;min-height:25px;color:var(--teal)}
#photos{display:grid;grid-template-columns:repeat(auto-fit,minmax(144px,1fr));gap:10px;margin:8px 0 3px}
.frame{padding:0;border-radius:8px;overflow:hidden;text-align:left;position:relative}
.frame img{display:block;width:100%;aspect-ratio:16/9;object-fit:contain;background:#ddd}
.frame[data-now=true]{outline:2px solid var(--teal)}.frame[data-before=true]{opacity:.47}
.frame .label{padding:7px 9px;display:block;line-height:1.45;font-size:13px}.frame strong{display:block;font-size:14px}
#modal{border:0;border-radius:12px;width:min(760px,94%);padding:18px;color:inherit}#modal::backdrop{background:#061c25bb}
#modal img{display:block;width:100%;margin:10px auto 0;border-radius:7px}#modal p{margin-top:8px}
@media(max-width:720px){main{padding:10px}.panel{padding:13px}.legend{gap:8px}h1{font-size:21px}header{gap:8px}#groups button{font-size:13px;padding:5px 8px}.numbers{gap:8px}#photos{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
</head>
<body><main>
<header><div><h1>整排设备巡检</h1><small>FlexED V8　/　软件仿真与真实 GPT-6.1 Terra medium 回执　/　开发数据</small></div>
<div class="strip" id="groups"></div></header>
<section class="panel"><div class="hgroup"><h2 id="mission"></h2><div id="summary"></div></div>
<div class="hgroup"><p class="small">逐台拍正面 S → 确认裂纹后近拍读号 D → 全部完成再返航 H</p>
<div class="legend"><span style="--c:#336a96">飞行和拍照</span><span style="--c:#d99a3b">单独等模型</span><span style="--c:#76818d">其他开销</span></div></div>
<div class="scroll"><table><thead><tr><th>选择方法</th><th>验收</th><th>实际秒数</th><th>时间分配</th><th>飞行拍照</th><th>单独等待</th><th>其他</th><th>请求次数</th><th>受限秒数</th><th>每问 6 秒估算</th></tr></thead><tbody id="results"></tbody></table></div>
<p class="memo" id="cap"></p>
<div class="hgroup" style="border-top:1px solid #d8e2e6;padding-top:12px;margin-top:12px"><label>选两种方法比较　<select id="left" aria-label="第一个方法"></select></label>
<label>与　<select id="right" aria-label="比较方法"></select></label></div>
<p id="widths"></p><p class="memo" id="contrast"></p>
<div id="clockPanel"><div class="controls"><label for="clock">假如每问都用 <b id="speed">6.0</b> 秒</label>
<input type="range" min="3.5" step="0.1" value="6" max="9" style="min-width:28px;flex:1;accent-color:var(--teal)" id="clock">
<button type="button" id="resetClock">恢复 6 秒</button></div>
<p class="memo" id="estimate" role="status"></p></div></section>
<section class="panel"><div class="hgroup"><h2 id="selected"></h2><div class="numbers" id="numbers"></div></div>
<p class="small" id="meaning"></p><p class="memo" id="receipt"></p><div id="handoff"></div><div id="route"></div><div id="choices" class="strip"></div>
<div class="lanes" id="lanes"><div class="lane" id="models"></div><div class="lane" id="body"></div><div class="pos"></div></div>
<div class="ruler" id="ruler"></div>
<div class="controls"><button type="button" id="play">回放 ×4</button><input id="scrub" type="range" min="0" step=".01" aria-label="回合内时间"><output id="stamp"></output></div>
<div id="phasehint" class="small"></div><div id="activity"></div><p class="small" id="decision"></p>
<div class="hgroup"><h2>仿真机载相机画面</h2><div class="small">点图看原图、拍摄和判读时刻。橙色短条代表拍照。</div></div>
<div id="photos"></div>
<p class="memo">编号只认确认裂纹后取得的下方近照。图中偶然出现的邻柜没有计入覆盖。已采用按最终报告引用的原片核对。计时从请求登记开始，包括连接与传输。连接超时也占一次，不代表服务已收到。</p>
</section>
<div class="small">不含仿真启动和起飞。各排对应不同开发版本，不做混合平均。原始图片随本地页面保存，未发布。</div>
</main>
<dialog id="modal"><div class="hgroup"><h2 id="picturetitle"></h2><button id="close" type="button">关闭</button></div><img alt="仿真机载相机原片" id="large"><p id="proof"></p></dialog>
<script id="dataset" type="application/json">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('dataset').textContent);
const by=id=>document.getElementById(id), f=x=>x.toFixed(2), picture=p=>'data:image/jpeg;base64,'+data.images[p.hh];
const label=k=>k==='H'?'起点':k==='R'||k.startsWith('home-leg-')?'返航中转':k.startsWith('via-')?'途经 '+k.slice(4):k[0]==='S'?k.slice(1)+' 号正面':k.slice(1)+' 号近拍';
let page,run,playing=false,frameID;
function chooseGroup(i){
  page=data.pages[i];
  by('groups').replaceChildren(...data.pages.map((p,j)=>{
    const b=document.createElement('button');b.setAttribute('aria-pressed',i===j);b.textContent=p.title;
    b.onclick=()=>chooseGroup(j);return b;
  }));
  by('mission').textContent=page.count+' 台机柜 · 同场景对照';
  by('summary').textContent=page.runs.filter(x=>x.pass_ok).length+' / '+page.runs.length+' 趟严格通过，合计 '+page.runs.reduce((s,r)=>s+r.calls,0)+' 次派发';
  by('cap').textContent='本组失败按 '+page.limit+' 秒计。未通过的实际秒数表示停止时刻。只对严格通过的路线按每问 6 秒重算，结果仅供参考。'+
   (page.runs.length<page.registered?'另有 '+(page.registered-page.runs.length)+' 个位置未派发。':'');
  const focal=page.runs.find(r=>r.key==='flexed'),serial=page.runs.find(r=>r.key==='common');
  const aligned=focal?.pass_ok&&serial?.pass_ok&&focal.calls===serial.calls&&focal.route.join()===serial.route.join();
  const groupsDiffer=page.runs.some(r=>r.key==='early-group'&&r.pass_ok&&focal?.pass_ok&&
       r.widths.join()!==focal.widths.join()&&r.route.join()===focal.route.join());
  for(const [id,key] of [['left','flexed'],['right',groupsDiffer?'early-group':aligned?'common':page.runs.some(r=>r.key==='original')?'original':page.runs.some(r=>r.key==='nearest-release')?'nearest-release':'without-history']]){
    const select=by(id);
    select.replaceChildren(...page.runs.map(v=>new Option(v.name,v.key)));
    select.value=(page.runs.find(v=>v.key===key)||page.runs[id==='left'?0:page.runs.length-1]).key;
    select.onchange=compare;
  }
  if(by('left').value===by('right').value && page.runs.length>1)
     by('right').value=page.runs.find(r=>r.key!==by('left').value).key;
  compare();
  choose(page.runs.find(x=>x.key==='flexed')||page.runs[0]);
}
function clockEstimate(){
  const [a,b]=['left','right'].map(id=>page.runs.find(v=>v.key===by(id).value));
  const t=Number(by('clock').value);
  by('speed').textContent=t.toFixed(1);
  const predict=r=>r.seconds-r.wait+r.prices.reduce((w,q)=>
    w+t-q.intervals.reduce((s,[l,u])=>s+Math.max(0,Math.min(q.speed*t,u)-l),0),0);
  by('clockPanel').hidden=a===b||!a.pass_ok||!b.pass_ok;
  if(by('clockPanel').hidden)return;
  const one=predict(a),two=predict(b);
  by('estimate').textContent='同价估算　'+a.name+' '+f(one)+' 秒，'+b.name+' '+f(two)+' 秒。'+
    (Math.abs(one-two)<.005?'两者持平。':a.name+(one<two?' 少用 ':' 多用 ')+f(Math.abs(one-two))+' 秒。')+
    '只调整已发出的问题和原有重叠。路线、回复与报告均固定，实际记录不变。';
}
by('clock').oninput=clockEstimate;
by('resetClock').onclick=()=>{by('clock').value='6';clockEstimate();};
function compare(){
  clockEstimate();
  const [a,b]=['left','right'].map(id=>page.runs.find(v=>v.key===by(id).value));
  const delta=x=>Math.abs(x)<.005?'相差不到 0.01 秒':(x>=0?'多用 ':'少用 ')+f(Math.abs(x))+' 秒';
  const percent=b.seconds>0&&Math.abs(a.seconds-b.seconds)>=.005?'（'+(100*Math.abs(a.seconds-b.seconds)/b.seconds).toFixed(1)+'%）':'';
  const route=r=>r.route.filter(v=>v.startsWith('D')).map(v=>v.slice(1)).join(' → ')||'无';
  const order=r=>r.route.filter(x=>x.startsWith('S')||x.startsWith('D')).map(label).join(' → ');
  const bundle=r=>r.name+' '+r.widths.join(' + ')+' 台（整趟 '+r.calls+' 次请求）';
  by('widths').textContent=a.pass_ok&&b.pass_ok&&a!==b?
    '按每次答复能交付几台正面来数，'+bundle(a)+'，'+bundle(b)+'。总请求数还包括出发、读号等环节。':'';
  const same=a!==b&&a.pass_ok&&b.pass_ok&&a.route.join()===b.route.join()&&a.calls===b.calls;
  const intro=same?'两趟路线相同，都问了 '+a.calls+' 次。'+a.name+' 模型请求总耗时'+delta(a.service-b.service)+'，与动作重叠的时间'+delta(a.shared-b.shared)+'。':
    a!==b&&a.pass_ok&&b.pass_ok&&route(a)===route(b)&&order(a)!==order(b)?
      '读号顺序相同，安排在不同阶段。'+a.name+' 依次查 '+order(a)+'。'+b.name+' 依次查 '+order(b)+'。':
      a.name+' 和 '+b.name+' 的近拍顺序分别为 '+route(a)+' 和 '+route(b)+'。';
  by('contrast').textContent=intro+(a===b?'请选两种方法。':!a.pass_ok||!b.pass_ok?
     '至少一趟未严格通过，实际用时单列，不能据此计算配对提速。':
     a.name+' 整项'+delta(a.seconds-b.seconds)+percent+'。飞行和拍照'+delta(a.body-b.body)+'，单独等待'+delta(a.wait-b.wait)+'，其他开销'+delta(a.other-b.other)+'。返航飞行已计入动作，两者分别用了 '+f(a.home_s)+' 和 '+f(b.home_s)+' 秒。');
}
function choose(x){
  stop();run=x;
  const max=Math.max(...page.runs.map(v=>v.seconds));
  by('results').replaceChildren(...page.runs.map(r=>{
    const row=document.createElement('tr');row.className=r===x?'pick':'';
    row.innerHTML='<td><button type="button">'+r.name+'</button></td><td class="'+(r.pass_ok?'yes':'no')+'">'+(r.pass_ok?'通过':r.reason)+'</td><td><b>'+f(r.seconds)+'</b></td>'+
    '<td class="bar"><div class="track"><span class="duration" style="width:'+100*r.body/max+'%"></span><span class="waiting" style="width:'+100*r.wait/max+'%"></span><span style="background:#76818d;width:'+100*r.other/max+'%"></span></div></td>'+
    '<td>'+f(r.body)+'</td><td>'+f(r.wait)+'</td><td>'+f(r.other)+'</td><td>'+r.calls+'</td><td>'+f(r.cost)+'</td><td>'+(r.pass_ok?f(r.sim):'—')+'</td>';
    row.onclick=()=>choose(r); return row;
  }));
  by('selected').textContent=x.name+' · 逐步核对';
  const meaning={
    'original':'GPT 每次选择一个动作，返航后另行提交报告。',
    'common':'保留相同的照片记录、授权和交付接口，关闭额外的执行调度。',
    'early-group':'有合法分组时尽早发出首问，再选能留足补查预算的后续分组。',
    'prior-pricing':'共用相同路线检查和请求预算，保留第 7 组的首站价格计算。',
    'without-approach':'使用与新版相同的执行器，把首段最坏情况的时间预留也用于估价。',
    'fixed-separate':'获准改序后，在预算允许时逐台问编号，等待中可以去下一台。',
    'typefly':'先让 GPT 写飞行步骤，可从流式回复中先执行已完整收到的动作。由相同模型按现场图像判断。',
    'srdrone':'先让 GPT 给出行为树，再按树中的条件执行。判断使用这趟实际取得的照片。',
    'without-history':'优先选择合法且问数较少的安排，符合条件时合并两张编号近照。',
    'flexed':'GPT 负责理解和判断。程序只在已获许可且能保留后续交付时，按历史耗时和风险调整执行。'
  };
  by('meaning').textContent=meaning[x.key]||'';
  by('numbers').innerHTML='<span><b>'+x.delivered+' / '+x.required+'</b>已交付字段</span><span><b>'+f(x.shared)+'</b>秒边等边做</span><span><b>'+x.advanced+'</b>张提前行动后采用</span>';
  const face='收到了 '+x.observed+' 项有对应照片的判断，报告中有 '+x.delivered+' 项通过核对。'+
    (x.back?'已回到起点和原朝向。':'未通过返航核验。')+
    (x.recovered_call?'第 '+x.recovered_call+' 问超时，后续规划补齐了证据。按登记规则仍记失败。':'')+
    (x.pair_option&&['flexed','without-history','fixed-separate','prior-pricing','without-approach','without-merge','without-transit','without-detail-merge','without-sweep','without-survey-transit','marginal-survey','without-variable','early-group','without-ordered','without-released-order','nearest-release','stationary-first','priority-first','without-many-order'].includes(x.key)?'先拍再合问 '+x.combined+' 次。':'');
  const extra=['flexed','without-history','fixed-separate','prior-pricing','without-approach','without-merge','without-transit','without-detail-merge','without-sweep','without-survey-transit','marginal-survey','without-variable','early-group','without-ordered','without-released-order','nearest-release','stationary-first','priority-first','without-many-order'].includes(x.key)?
    '本地比较合计 '+f(x.compute)+' 毫秒。'+(x.permission?
       (x.granted?'GPT 允许调整旧回访。':'GPT 未给调整旧回访的授权。')+
       '推迟近拍 '+x.changed+' 次，另做现场复核 '+x.reconsidered+' 次。':''):'';
  const cover=x.reserves?' 另拍了 '+x.reserves+' 张备用照，报告采用 '+x.reserve_used+' 张。':'';
  by('receipt').textContent=face+extra+cover+(x.order_updates?' 获准重排编号 '+x.order_updates+' 次。':'')+' 实耗包含飞行、拍摄、单独等待及其他开销。';
  by('handoff').textContent=x.approvals.map(q=>
    f(q.time)+' 秒，尚有 '+q.count+' 项已获准的读号任务。GPT 建议先去第 '+q.asked.slice(1)+' 台。'+q.text+'。'+
    (q.executed?(q.stage==='after'?'随后到第 '+q.executed.slice(1)+' 台。':'')+
     (q.bound?'报告最终包含该台编号和近照。':'未确认该台编号及近照进入报告。'):'没有对应的到站记录。')).join(' ');
  const marks=[];
  function jump(step,text,kind){
    const span=x.model.find(z=>z[3]===step);if(!span)return;
    const b=document.createElement('button');b.textContent=text;b.className=kind;
    b.title='查看第 '+step+' 次请求';b.onclick=()=>{stop();seek((span[0]+span[1])/2);};marks.push(b);
  }
  for(const q of x.switches){
    let action=q.choice==='combine'?'合问':'逐问';
    let reason=q.reason==='return-risk'?'，另有折返风险':'';
    const sign=q.gain<0?'估计多用 ':'估计可省 ';
    const title=q.pattern?'整排按 '+q.pattern.join(' + ')+' 台分组':q.site+' 与 '+q.target;
    jump(q.step,title+' · '+sign+f(Math.abs(q.gain))+' 秒'+reason+' → '+action,'choice');
  }
  for(const q of x.partial){
    jump(q.step,'第 '+q.step+' 问 · 先经过 '+q.via+' 再去 '+q.target+'，与请求重叠 '+f(q.seconds)+' 秒，未加拍','attached');
  }
  for(const q of x.joint){
    jump(q.step,'第 '+q.step+' 问 · '+(q.issued?'主动合问':'模型同答')+' '+q.fields.join('、'),'attached');
  }
  for(const q of x.checkpoints){
    const b=document.createElement('button');b.textContent=f(q.at)+' 秒 · '+q.text;b.className='choice';
    b.onclick=()=>{stop();seek(q.at);};marks.push(b);
  }
  by('choices').replaceChildren(...marks);
  by('route').replaceChildren(...['H',...x.route].map((k,i)=>{
    const badge=document.createElement('span');badge.className='step'+(k.startsWith('D')?' detail':'');
    badge.textContent=i===0?'出发':k==='H'?'回到起点':label(k);return badge;
  }));
  function lane(destination,title,spans){
    const el=by(destination);el.innerHTML='<em>'+title+'</em>';
    for(const [a,b,k,what] of spans){
      const q=document.createElement('button');q.className='segment '+k;q.style.left=100*a/x.seconds+'%';q.style.width=100*(b-a)/x.seconds+'%';
      const name=k==='model'?'第 '+what+' 问 '+(x.comments[what]||''):(k==='move'?'飞往':'拍摄')+label(what);
      q.title=name+'　'+f(a)+' 至 '+f(b)+' 秒';
      const clock=k==='model'&&x.phase_marks[what];
      if(clock){
        if(clock.first!=null){
          const boundary=Math.max(0,Math.min(100,100*clock.first/(b-a)));
          q.style.background='linear-gradient(to right,#09695f '+boundary+'%,#196988 '+boundary+'%)';
          q.title+='，发出后 '+f(clock.first)+' 秒出现首段文字';
        }
        if(clock.failed){q.style.background='#a14624';q.title+=clock.connecting?'，建立连接超时，未写出请求':clock.headers==null?'，中止前未收到响应头':'，回复未完成';}
      }
      q.setAttribute('aria-label',q.title);
      if((b-a)/x.seconds>.036)q.textContent=k==='model'?what:what.startsWith('home-leg-')?'返':what;
      q.onclick=()=>{stop();seek((a+b)/2)};el.append(q);
    }
  }
  lane('models','模型',x.model);lane('body','飞行与拍照',x.motion);
  by('phasehint').textContent=Object.keys(x.phase_marks).length?'模型时间条中，绿色为等待首段文字，蓝绿色为文字开始返回到完整答复，棕色为请求中止。点时间条查看实测时刻。':'';
  by('ruler').replaceChildren(...[0,1,2,3,4].map(n=>{const item=document.createElement('span');item.style.left=(n*25)+'%';item.textContent=(x.seconds*n/4).toFixed(1);return item;}));
  by('photos').replaceChildren(...x.photos.map((p,i)=>{
    const q=document.createElement('button');q.className='frame';
    q.innerHTML='<img alt="'+label(p.site)+'原片" src="'+picture(p)+'"><span class="label"><strong>'+label(p.site)+' · '+f(p.at)+' s</strong>'+
      (p.label||(p.call?'报告有引用，整项未通过':p.spare?'备用照，未采用':'未作交付证据'))+(p.within?' · 等待中拍好':p.advanced?' · 提前出发':'')+'</span>';
    q.onclick=()=>{stop();seek(p.at);by('large').src=picture(p);by('picturetitle').textContent=x.name+' · '+label(p.site);
      by('proof').textContent=f(p.at)+' 秒取图。'+(p.label?'第 '+p.call+' 次请求在 '+f(p.judged)+' 秒给出判读，报告采用这张原片。结果为'+p.label+'。':p.call?'第 '+p.call+' 次请求给出的判断有本张图支持，但整项未通过。':'这张照片没有作为通过验收的最终交付证据。');
      by('modal').showModal();};return q;
  }));
  by('scrub').max=x.seconds;seek(x.seconds);
}
function seek(seconds){
  const t=Math.max(0,Math.min(run.seconds,seconds));
  by('scrub').value=t;by('stamp').textContent=f(t)+' 秒';by('lanes').style.setProperty('--pos',100*t/run.seconds+'%');
  const msg=[];
  for(const [a,b,k,w] of [...run.model,...run.motion])if(t>=a&&t<b) msg.push(k==='model'?'正在等第 '+w+' 次回复':(k==='move'?'正在飞往':'正在拍摄')+label(w));
  const words=t>=run.seconds-.005?(run.pass_ok?'结束 · 已完成检查、读号和返航':'结束 · '+run.reason):msg.join('，')||'准备或处理回包';
  by('activity').textContent=words;
  const active=run.model.find(([a,b])=>t>=a&&t<b);
  const note=active&&run.comments[active[3]]?run.comments[active[3]]:run.advance_count?'本回合提前出发 '+run.advance_count+' 次，其中 '+run.advanced+' 张原片进入最终报告。':'';
  const stage=active&&run.phase_marks[active[3]];
  const info=stage?(stage.first!=null?'首段文字在 '+f(active[0]+stage.first)+' 秒出现，完整请求用时 '+f(active[1]-active[0])+' 秒。':stage.connecting?'连接未建立，图片没有发出。':stage.failed&&stage.headers==null?'这次请求中止前未收到响应头。':''):'';
  const hit=run.checkpoints.filter(v=>v.at<=t+.0001 && t-v.at<1.75).pop();
  by('decision').textContent=(info+' '+(hit?hit.text:note)).trim();
  let last=-1;run.photos.forEach((p,i)=>{if(p.at<=t+.0001)last=i});
  [...by('photos').children].forEach((q,i)=>{q.dataset.before=i>last;q.dataset.now=i===last&&t<run.seconds-.005;});
}
function stop(){playing=false;cancelAnimationFrame(frameID);by('play').textContent='回放 ×4';}
by('play').onclick=()=>{
 if(playing){stop();return;}
 let at=+by('scrub').value;if(at>=run.seconds-.02)at=0;
 const start=performance.now();playing=true;by('play').textContent='暂停';
 function animate(now){if(!playing)return;const t=at+(now-start)*.004;seek(t);if(t>=run.seconds)stop();else frameID=requestAnimationFrame(animate);}
 frameID=requestAnimationFrame(animate);
};
by('scrub').oninput=e=>{stop();seek(Number(e.target.value))};by('close').onclick=()=>by('modal').close();
chooseGroup(data.pages.length-1);
</script></body></html>"""


def main():
    ap=ArgumentParser()
    ap.add_argument("groups",nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if BASE.resolve() not in args.out.resolve().parents or args.out.suffix!=".html":
        raise ValueError("Only the ignored, local report directory may contain original images")
    data=collect(args.groups)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf8") as doc:
        doc.write(HTML.replace("__DATA__",json.dumps(data,ensure_ascii=False,allow_nan=False).replace("<","\\u003c")))
    print(len(data["images"]),"distinct local exposures",len(data["pages"]),"groups")


if __name__=="__main__":
    main()
