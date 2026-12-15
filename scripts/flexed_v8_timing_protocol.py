"""Prospective permission separation, on the existing public cameras.

Frozen development receipts only. No address, grade, object identity,
photo or requested target is exported. A failed service has no outcome.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_generalization import ARM,ORDERS,EXPECTED,path
from scripts.flexed_v8_mobile_analysis import BASE,audit
from scripts.flexed_v8_diagnostics import write

ROOT=BASE/"timing-01"
SOURCE=ROOT/"services.json"
SERIES=ROOT/"series.json"
HISTORY=tuple(k for k in range(1,35) if k!=11)


PROSPECTIVE=(35,36,37,38)
TEMPLATES=(33,1,25,34)
SERVICE_HASH="111cebed01ac987615b5c2eaeccfa127f73a063a0a16775718015abf2970ba81"
SERIES_HASH="beec50eeb32059aa7991e54ca07f7d37997cb827741d92ac8391cf90469c4c3a"
FORMAT=" 每条证据请用拍照工位名（如 S1、D1）作 object_id，按相机说明记录该项事实和照片号。实际物品编号属于照片读数。"
SCOPE=dict(parallel=True,combine=True,defer=True)


def trial(n):
    from random import Random
    from experiments.task_attack.tasks import make_task
    i=PROSPECTIVE.index(n)
    source=read(path(TEMPLATES[i]))
    transfer=dict(source["transfer"])
    instruction=source["instruction"]
    if transfer.get("mode")=="paired":
        names=transfer["public_names"]
        statement,spec,_=make_task(transfer["family"],[dict(identity=k,temperature=0) for k in names],
                                  Random(920000+n))
        instruction=statement.partition(" 报告中以 object_id")[0]
        if spec["required"]!=transfer["properties"]:
            raise ValueError("Unsupported camera")
    else:
        transfer["max_surveys"]=4
    template=read(path(33))
    template.pop("pair_clock_sha256")
    return dict(template,id="row-cross%02d"%n,seed=610840+n,cohort="task-constraints-01",
                purpose="Separate hard task constraints from timing proposals. Four new layouts, no mid-block change.",
                instruction=instruction+FORMAT,transfer=transfer,service_set_sha256=SERVICE_HASH,
                series_sha256=SERIES_HASH,execution_scope=dict(SCOPE),
                order=[ARM[j] for j in ORDERS[i]])


def controls(cfg):
    from research.flexed_v8.inspection import Inspection
    from research.flexed_v8.dual_sensor import TwoViews
    from research.flexed_v8.task_constraints import TimingScope
    t=cfg["transfer"]
    base=cfg["instruction"]
    if not base.endswith(FORMAT) or cfg.get("execution_scope")!=SCOPE:
        raise ValueError("Unverified service scope")
    exposed=(TwoViews.public(t,base) if t.get("mode")=="paired" else Inspection.load(t))
    return dict(policy=dict(cfg["policy"]),motion_budget=cfg["motion_budget"],inspection=exposed,
                timing_scope=TimingScope.issued(base,exposed,**cfg["execution_scope"]))


def frozen(cfg,reg=None):
    for src,field in ((SOURCE,"service_set_sha256"),(SERIES,"series_sha256")):
        if (digest(src)!=cfg[field] or reg and reg["files"][str(src)]!=cfg[field]):
            raise ValueError("Unverified prior service source")
    return [Path("scripts/flexed_v8_timing_protocol.py"),SOURCE,SERIES,
            *[path(n) for n in (*PROSPECTIVE,*TEMPLATES)]]


def service_type(t,view):
    if t.get("scope")=="one":
        # Do not import a named stop distribution into an all-station task.
        return None
    if t.get("mode") in ("paired","survey"):
        if view=="S" and "blocked" in t.get("properties",[]):
            return "blocked"
        if view=="D" and "extinguisher_present" in t["properties"]:
            return "extinguisher_present"
        return None
    return t["first" if view=="S" else "second"]


def services(*,paired=False,history=HISTORY,include_search=False,include_writes=False,include_equipment=False):
    rows=[]
    sample=defaultdict(lambda:defaultdict(list))
    for ix,n in enumerate(history):
        folder=BASE/("row-cross%02d"%n)
        cfg=read(folder/"registration.json")["config"]
        if (cfg["model"]!="gpt-6.1-terra" or cfg["study"]!="development"
                or cfg["effort"]!="medium" or cfg["count"]!=4):
            raise ValueError("Different deployment")
        for arm in ARM:
            audit(folder/arm,cfg)
            f=folder/arm/"private/robot"
            calls=lines(f/"model_calls.jsonl")
            receipts={v["call"]:v for v in lines(f/"scheduler.jsonl") if v["event"]=="receipt"}
            checked=set()
            for j,r in enumerate(calls,1):
                previous=set(checked)
                checked.update(k for k in receipts.get(j,{}).get("accepted",[]) if k.startswith("S"))
                q=r["input"].get("question_photos",[])
                if not q or len({v["view"][0] for v in q})>1:
                    continue
                field=service_type(cfg["transfer"],q[0]["view"][0])
                if (include_search and cfg["transfer"].get("scope")=="one"
                        and q[0]["view"].startswith("S")):
                    field="identity_match"
                if not field:
                    continue
                if (shown_ids(r["input"])!=[v["image_id"] for v in q]
                        or len(set(shown_ids(r["input"])))!=len(q) or r["model"]!=cfg["model"]
                        or len({v["view"] for v in q})!=len(q) or r["reasoning_effort"]!=cfg["effort"]):
                    raise ValueError("Changed source, model or attachment")
                duration=r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]
                if not 0<duration<=cfg["policy"]["service_bound"]:
                    raise ValueError("Clock outside service bounds")
                result=r.get("output") or {}
                error=(r.get("error") or {}).get("code")
                known=receipts.get(j,{}).get("accepted",[])
                outcomes=[]
                for pos in q:
                    if pos["view"] not in known:
                        continue
                    item=[v for v in result.get("records",[]) if isinstance(v,dict)
                          and v.get("evidence_image_id")==pos["image_id"]]
                    if len(item)!=1:
                        continue
                    raw=item[0].get("facts") or {}
                    record=raw.get("reading",raw.get("fixture",raw))
                    value=record.get(field) if isinstance(record,dict) else None
                    if field=="identity_match" and isinstance(record,dict):
                        match=record.get("possible" if cfg["transfer"].get("mode")=="paired" else "selected")
                        if type(match) is bool and isinstance(record.get("asset_id"),str):
                            outcomes.append(match)
                    if (field=="asset_id" and type(value) is str and value.strip()):
                        outcomes.append(True)  # Has a reading. The ID itself is never exported.
                    if field=="box_count" and type(value) is int or (
                            (field in ("blocked","extinguisher_present") or include_equipment and field=="cracked")
                            and type(value) is bool):
                        outcomes.append(value)
                status=error or ("complete" if len(outcomes)==len(q) else "unresolved")
                rows.append(dict(block="layout-%02d"%ix,field=field,n=len(q),duration=duration,
                                 outcome=outcomes if status=="complete" else [],status=status))
                if include_search:
                    rows[-1].update(rank=1+len(previous) if field=="identity_match" else 0)
                if include_writes:
                    offset=r.get("connection_phase_seconds",{}).get("submitted")
                    if (offset is None and not error or offset is not None and
                            (type(offset) not in (int,float) or not 0<=offset<=duration)):
                        raise ValueError("Inconsistent local submission history")
                    rows[-1]["write_s"]=offset
                if ((field in ("blocked","box_count") or include_equipment and field=="cracked")
                        and q[0]["view"][0]=="S" and len(q) in (1,4)):
                    sample[(field,ix)][arm].append((tuple(z["view"] for z in q),rows[-1]))
    if not paired:
        return rows
    # One paired price per actual layout. Use all terminal service
    # receipts, never choose the fastest program within a layout.
    pairs=[]
    for (field,ix),arms in sorted(sample.items()):
        singles=[]
        whole=[]
        incomplete=False
        for visits in arms.values():
            individual=[(k[0],r) for k,r in visits if len(k)==1]
            if individual:
                if len(individual)==len({k for k,_ in individual})==4:
                    singles.append(individual)
                else:
                    incomplete=True
            whole.extend((k,r) for k,r in visits if len(k)==4)
        if not singles or not whole:
            continue
        envelopes=[]
        for series in singles:
            for order,group in whole:
                left=[r for _,r in series]
                okay=all(r["status"]=="complete" for r in [group,*left])
                if okay:
                    reference=dict(zip(order,group["outcome"]))
                    okay=all(reference[k]==r["outcome"][0] for k,r in series)
                envelopes.append(dict(single=[r["duration"] for r in left],group=group["duration"],
                                      matching=okay,outcome=[r["outcome"][0] for r in left] if okay else []))
                if include_search:
                    envelopes[-1].update(single_status=[r["status"] for r in left],
                                         group_status=[group["status"]])
        pairs.append(dict(field=field,block="layout-%02d"%ix,incomplete=incomplete,envelopes=envelopes))
    return pairs


def describe(rows):
    layouts=defaultdict(set)
    counts=Counter()
    failures=Counter()
    for r in rows:
        key=(r["field"],r["n"])
        counts[key]+=1
        if r["status"]=="complete":
            layouts[key].add(r["block"])
        else:
            failures[key]+=1
    for key,count in sorted(counts.items()):
        print(*key,"calls",count,"complete blocks",len(layouts[key]),"unresolved or failed",failures[key])


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("command",choices=["export","series","verify"])
    args=ap.parse_args()
    if args.command=="export":
        ROOT.mkdir(parents=True,exist_ok=True)
        write(SOURCE,services())
    if args.command in ("series","export"):
        write(SERIES,services(paired=True))
    if read(SERIES)!=services(paired=True):
        raise ValueError("Matched service history changed")
    print(digest(SERIES))
    if read(SOURCE)!=services():
        raise ValueError("History changed")
    print(digest(SOURCE))
    describe(read(SOURCE))
