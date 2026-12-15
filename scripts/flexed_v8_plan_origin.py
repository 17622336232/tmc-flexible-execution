"""Attribute choices to the first model program, authorization or scheduler.

Offline only. A width in a returned program, an issued request and evidence
in the final report are three independent observations. Keep all three.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re
from statistics import mean
from xml.etree import ElementTree

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_cross import first_price
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit

OLD=tuple(i for i in range(1,20) if i!=11)
ROOT=BASE/"plan-origin-01"
PAPERS=("srdrone","typefly")


def authored(answer,method,sites):
    """Read only literal user-level Probe ports. Do not execute model text."""
    if not isinstance(answer,dict):
        return dict(program=False,whole=False,guards=False,found=False)
    args=[]
    if method=="srdrone":
        code=answer.get("xml","")
        try:
            if "<!" in code or len(code)>65536:
                raise ValueError()
            nodes=list(ElementTree.fromstring(code).iter())
        except (ValueError,ElementTree.ParseError,TypeError):
            nodes=[]
        ok=bool(nodes)
        args=[j.get("name","") for j in nodes if j.tag=="Probe"]
        guards=any(j.tag in ("Visible","Fallback","Inverter") for j in nodes)
        found=any(j.tag=="Visible" and j.get("name")=="found" for j in nodes)
    else:
        code=answer.get("program","")
        ok=bool(code) and isinstance(code,str)
        if not ok:
            code=""
        args=re.findall(r"""(?:^|[;{}=\s])p\(\s*'([S0-9| ]+)'\s*\)""",code)
        guards="?" in code
        found=bool(re.search(r"""iv\(\s*['"]found['"]\s*\)""",code))
    return dict(program=ok,whole=any(sorted(k.strip() for k in arg.split("|"))==sorted(sites)
                                      for arg in args),guards=guards,found=found)


def positions(q):
    return [r.get("view",r.get("station")) for r in q]


def decision(records):
    for ev in records:
        if ev["event"] in ("survey-choice","whole-declined") and ev["step"]==2:
            d=ev.get("decision",ev)
            return {k:d[k] for k in ("selected","why","gain_s","single_reference_s","measured_upper_s",
                                     "motion_and_spares_s","before_role_adjustment","proof","comparison") if k in d}
    return {}


def inspect(n):
    root=BASE/("row-cross%02d"%n)
    cfg=read(root/"registration.json")["config"]
    if (cfg["id"]!=root.name or cfg["study"]!="development" or cfg["count"]!=4
            or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"
            or len(cfg["order"])!=4 or set(cfg["order"])!=set(PAPERS+("flexed","original"))):
        raise ValueError("Different experiment")
    t=cfg["transfer"]
    kind=("conditional" if t.get("mode")!="survey" else
          "target" if t.get("scope")=="one" else "all")
    sites=["S%d"%i for i in range(1,cfg["count"]+1)]
    out=dict(group=cfg["id"],scope=kind,scene=t["scene"],family=t["family"],arms={})
    for method in cfg["order"]:
        f=root/method
        stats=audit(f,cfg)
        grade=read(f/"grade.json")
        p=f/"private/robot"
        calls=lines(p/"model_calls.jsonl")
        events=lines(p/"scheduler.jsonl")
        first=calls[0].get("output")
        served=[]
        for index,c in enumerate(calls,1):
            data=c["input"]
            q=data.get("question_photos") or data.get("pending_surveys") or []
            if not q:
                continue
            ids=[r["image_id"] for r in q]
            keys=positions(q)
            if (len(ids)!=len(set(ids)) or not set(ids)<=set(shown_ids(data))
                    or len(shown_ids(data))!=len(c["image_sha256"])):
                raise ValueError("Unbound observed request")
            delivered=[k for k in sites if grade["evidence"].get(k,{}).get("call")==index
                       and grade["evidence"][k]["source"] in ids]
            served.append(dict(call=index,role="read" if data.get("question_photos") else "control",
                               photos=len(ids),whole=sorted(keys)==sites,returned=bool(c.get("output")),
                               used=len(delivered)))
        arm=dict(passed=grade["strict"],calls=len(calls),after_entry=len(calls)-1,returned=bool(first),
                 first_s=calls[0]["wall_seconds"],wait_s=stats["wait_s"],elapsed_s=stats["elapsed_s"],
                 restricted_s=stats["restricted_s"],issued=served,
                 whole=any(s["whole"] for s in served),
                 adopted=any(s["whole"] and s["used"]==len(sites) for s in served))
        if method in PAPERS:
            arm.update(authored=authored(first,method,sites))
        if method=="flexed":
            w=(first or {}).get("work") or {}
            grant=next((r for r in events if r["event"]=="work-update" and r["call"]==1),{})
            arm.update(grant=bool(grant.get("scope")),group_permitted=bool(grant.get("on_survey")),
                       verified=bool(grant.get("finish")),asked_group=w.get("on_survey")=="group",
                       reader=w.get("on_read"),basis=w.get("basis"),decision=decision(events))
            if n in range(14,20):
                arm["prefix_only"]=first_price(cfg["id"])
        out["arms"][method]=arm
    return out


def historical_probes():
    """All four-view Probe services on the previous compatible full inventories.

    The earlier contract is identified only by the public camera interface.
    Include both papers in each block, never cherry-pick the faster one.
    No layout, answer, photo, task key or reviewer data enters control.
    """
    from scripts.flexed_v8_row import public_controls
    from research.flexed_v8.mobile_baselines import read_instruction
    blocks=[]
    for n in OLD:
        root=BASE/("row-cross%02d"%n)
        cfg=read(root/"registration.json")["config"]
        if "read_clock_sha256" not in cfg or cfg["transfer"].get("scope")!="all":
            continue
        schema=public_controls(cfg)["inspection"]
        prompt_hash=sha256(read_instruction(schema).encode()).hexdigest()
        block=[]
        for method in PAPERS:
            f=root/method
            report=audit(f,cfg)
            grade=read(f/"grade.json")
            for ix,c in enumerate(lines(f/"private/robot/model_calls.jsonl"),1):
                photos=c["input"].get("question_photos",[])
                if len(photos)!=4:
                    continue
                if (c["instructions_sha256"]!=prompt_hash or len(c["image_sha256"])!=4
                        or shown_ids(c["input"])!=[p["image_id"] for p in photos]
                        or len(set(positions(photos)))!=4 or c["reasoning_effort"]!="medium"
                        or c["model"]!=cfg["model"] or cfg["study"]!="development"):
                    raise ValueError("Mismatched role or verification source")
                used=bool(report["passed"] and all(
                    grade["evidence"].get(p["view"],{}).get("call")==ix
                    and grade["evidence"][p["view"]]["source"]==p["image_id"] for p in photos))
                t=c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"]
                block.append(dict(seconds=t,valid=used))
        blocks.append(block)
    return blocks


def counts(rows):
    result={}
    for scope in ("all","target","conditional"):
        part=[r["arms"] for r in rows if r["scope"]==scope]
        if not part:
            continue
        x=dict(n=len(part))
        for m in (*PAPERS,"flexed","original"):
            seq=[r[m] for r in part]
            y={k:sum(r[k] for r in seq) for k in ("passed","returned","whole","adopted","calls")}
            y.update(restricted_s=mean(r["restricted_s"] for r in seq))
            if m in PAPERS:
                y.update(written=sum(r["authored"]["whole"] for r in seq),
                         written_and_sent=sum(r["authored"]["whole"] and r["whole"] for r in seq),
                         stop_test=sum(r["authored"]["found"] for r in seq))
            if m=="flexed":
                y.update(permitted=sum(r["group_permitted"] and r["verified"] for r in seq),
                         priced=sum("gain_s" in r["decision"] for r in seq))
            x[m]=y
        result[scope]=x
    return result


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--groups",nargs="+",type=int,default=OLD)
    opt=parser.parse_args()
    if len(set(opt.groups))!=len(opt.groups):
        raise ValueError("Repeated development position")
    rows=[inspect(n) for n in opt.groups]
    opt.out.mkdir(parents=True,exist_ok=False)
    write(opt.out/"choices.json",rows)
    write(opt.out/"summary.json",counts(rows))
    if tuple(opt.groups)==OLD:
        write(opt.out/"timings.json",historical_probes())
        print("Probe clocks",digest(opt.out/"timings.json"))
    print(counts(rows))
