"""Small one-shot, same-exposure probe of the final two read decisions.

All ordinary FlexED six-bay runs from introduction of the three-front
schedule through the receipt fix are eligible, in chronological order.
Forecast the time difference before inspecting the new response. Never
publish an alternate arrival or settle a complete task using these calls.
"""
from argparse import ArgumentParser
import json
import fcntl
from hashlib import sha256
from pathlib import Path
from statistics import mean,median
from research.flexed_v8.intent import Intention,release_finish
from research.flexed_v8.mobile import Ledger

from research.flexed_v8.history import digest
from research.flexed_v8.mobile import resolve_station
from research.flexed_v8.referee import read,lines
from scripts import flexed_v8_detail_photos as fixed
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,overlap_at
from scripts.flexed_v8_packet_replay import verified,exposures

ROOT=BASE/"row-detail-dev03"
GROUPS=tuple("row-dev%d"%i for i in range(15,20))


def before_read(check,payload,n):
    scene=payload["scene_conditions"]
    ledger=Ledger(tuple(k for k in scene["service_poses"] if k.startswith("S")),scene["state_version"])
    grant=Intention()
    with check("private/robot/model_calls.jsonl").open() as stream:
        for _ in range(n-1):
            q=json.loads(next(stream))
            ledger.accept(q["output"],exposures(check,q),q["return_monotonic_seconds"])
            grant=grant.update(ledger.sites,q["output"],ledger.facts,ledger.conflict)
            ledger.offer=grant.order
    actual=[{k:v for k,v in r.items() if k!="note"} for r in payload["records"]]
    if ledger.conflict or ledger.violations or actual!=list(ledger.rows.values()):
        raise ValueError("Mismatched records in prefix")
    return ledger,grant


def input_only(group):
    return fixed.binding(group,native_config=True,match_registered_task=True)


def exposure_admission(group,job):
    prompt,payload,images,meta=job
    ep=BASE/group/"flexed"
    check=verified(ep)
    n=meta["step"]
    # Only a prefix header and the previous physical price, never the
    # first ID response, enter the candidate-generating protocol.
    with check("private/robot/model_calls.jsonl").open() as f:
        for _ in range(n):
            line=next(f)
    raw=json.loads(line.split(', "output":',1)[0].split(', "error":',1)[0]+"}")
    ledger,grant=before_read(check,payload,n)
    if not (grant.on_finish and grant.on_owed and len(ledger.outstanding)==2):
        raise ValueError("Missing prior consent to defer or return")
    items=payload["pending_details"]
    expected=[q["station"] for q in items]
    if (n!=4 or len(items)!=2 or len(images)!=3 or not all(meta["separate_releases"])
            or not prompt.endswith(fixed.NOTICE)
            or sha256(prompt[:-len(fixed.NOTICE)].encode()).hexdigest()!=raw["instructions_sha256"]
            or len(payload["records"])!=6 or set(r["object_id"] for r in payload["records"])!=
                {"S%d"%k for k in range(1,7)}
            or any(set(r["facts"])!={"cracked"} for r in payload["records"])
            or any(payload[k]!=raw["input"][k] for k in ("records","memory","recent_actions","authorized_task"))
            or raw["input"]["current_image_id"]!=items[0]["image_id"]):
        raise ValueError("Unmatched pre-read content")
    chosen=[]
    for log in lines(check("private/robot/scheduler.jsonl")):
        if log["t"]>=raw["dispatched_monotonic_seconds"]:
            break
        if log["event"]=="detail-choice" and log["step"]==n:
            chosen.append(log)
    decision,=chosen
    if (list(decision["pending"])!=expected or decision["selected"]!="single" or
        not decision["proof"]["ok"] or decision["value"]["reason"]!="matched"):
        raise ValueError("No paired price before dispatch")
    seg=lines(check("private/flight/flight.jsonl"))
    first,second=[read(check("private/robot/"+r["image_id"]+".json")) for r in items]
    legs=[v["key"] for v in seg if v["event"]=="move_end" and first["received"]<v["t"]<second["camera_begin"]]
    if not legs or legs[-1]!=expected[-1] or any(not k.startswith("via-S") for k in legs[:-1]):
        raise ValueError("An intervening unmodeled visit")
    value=decision["value"]
    return dict(receipts=digest(ep/"digests.json"),prompt=sha256(prompt.encode()).hexdigest(),payload=payload,
         images=[sha256(row["data"]).hexdigest() for row in images],metadata=meta,route=legs,
         authorized_reorder=grant.on_order,
         forecast={k:value[k] for k in ("gain_s","mean_gain_s","ordinary_floor_s","paired_upper_s",
              "body_s","max_observed_s","stress_required")},selection=decision["selected"])


def register():
    cases={}
    prior=[]
    for pattern,level in (("row-*/*/model_calls.jsonl",0),("row-*/*/private/robot/model_calls.jsonl",2)):
        for path in BASE.glob(pattern):
            if ROOT in path.parents or not (path.parents[level]/"digests.json").exists():
                continue
            for q in lines(path):
                # Only match other explicitly paired requests. A history
                # illustration in a one-field question is not a joint read.
                if q.get("input",{}).get("pending_details"):
                    prior.append(set(q["image_sha256"]))
    for group in GROUPS:
        job=input_only(group)
        if not job:
            raise ValueError("Unmatched cohort, no dispatch")
        entr=exposure_admission(group,job)
        pics=tuple(entr["images"])
        if any(set(pics[1:])<=old for old in prior):
            raise ValueError("Already explicitly asked")
        if any(r["images"]==entr["images"] for r in cases.values()):
            raise ValueError("Repeated input")
        cases[group]=entr
    files=[Path(__file__),Path(fixed.__file__),Path("scripts/flexed_v8_online.py"),
           Path("scripts/flexed_v8_mobile_pairs.py"),Path("scripts/flexed_v8_report.py"),
           Path("scripts/flexed_v8_mobile_analysis.py"),Path("scripts/flexed_v8_packet_replay.py"),
           Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py")]
    files+=sorted(Path("research/flexed_v8").glob("*.py"))
    return dict(inputs=cases,order=list(GROUPS),files={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files},
          config=fixed.CONFIG,max_sends=len(cases),model="gpt-6.1-terra",effort="medium",
          scope="One distinct terminal ID question on authorized images per eligible ordinary group. "
          "No new flight, online grade or added claim of completion. Cap five, stop on external error.")


def run(plan):
    if (plan!=register() or (ROOT/"summary.json").exists()
            or any(not (BASE/"row-dev19"/k/"digests.json").exists()
                   for k in read(BASE/"row-dev19/registration.json")["config"]["order"])):
        raise ValueError("Unclosed earlier trial or changed registration")
    groups=read(BASE/"row-dev19/registration.json")["config"]
    count=sum(len(lines(BASE/"row-dev19"/k/"private/robot/sends.jsonl")) for k in groups["order"])
    if count+plan["max_sends"]>groups["max_sends"]:
        raise ValueError("No room for the separate five fixed-image requests")
    sealed=fixed.metered(plan,ROOT)
    if any(q.get("error") for g,q in sealed):
        raise RuntimeError("An earlier service failed. No more dispatches")
    for group in plan["order"][len(sealed):]:
        inputs=input_only(group)
        if exposure_admission(group,inputs)!=plan["inputs"][group]:
            raise ValueError("Unmatched payload")
        prompt,payload,images,_=inputs
        ep=ROOT/group
        ep.mkdir(exist_ok=False)
        write(ep/"start.json",dict(registration=digest(ROOT/"registration.json")))
        try:
            fixed.client(ep,plan["config"]).request(prompt,payload,images)
        except Exception as e:
            write(ep/"failure.json",dict(type=type(e).__name__,code=getattr(e,"code",None)))
        write(ep/"digests.json",{p.name:digest(p) for p in ep.iterdir() if p.is_file()})
        print(group,"sealed",flush=True)
        if (ep/"failure.json").exists():
            break
def authorized_finish(ep,ref,r):
    """A complete pair and return consent are necessary, not a simulated arrival."""
    check=verified(ep)
    payload=ref["payload"]
    ledger,prior=before_read(check,payload,ref["metadata"]["step"])
    reply=r.get("output") or {}
    if not isinstance(reply,dict) or not isinstance(reply.get("action"),dict):
        return False
    attached={}
    for item,h in zip(payload["pending_details"],ref["images"][1:]):
        name=item["image_id"]
        p=read(check("private/robot/"+name+".json"))
        if p["key"]!=item["station"] or p["sha256"]!=h or p["camera_begin"]<ledger.released[item["object_id"]]:
            raise ValueError("Unreleased, wrong or stale photo")
        attached[name]=p
    # Two different monotonic epochs. Use only exposure order inside
    # the historical clock. No claim about where an actual robot is.
    accepted=ledger.accept(reply,attached,max(p["received"] for p in attached.values()))
    if (len(accepted)!=2 or not ledger.permits("H") or ledger.violations or ledger.conflict
            or set(accepted)!={q["station"] for q in payload["pending_details"]}):
        return False
    now=prior.update(ledger.sites,reply,ledger.facts,ledger.conflict)
    action=reply["action"]
    goal=resolve_station(action.get("goal"),payload["scene_conditions"]["service_poses"])
    explicit=reply.get("report") or {}
    return bool(release_finish(prior,now,reply,ledger,goal) or
                (action.get("type")=="move" and goal=="H" and isinstance(explicit,dict)
                 and explicit.get("include_verified") is True and explicit.get("outcome")=="accepted"
                 and not explicit.get("records")))


def costs(blocked,seconds,overlap,setup,previous_setup,valid):
    return dict(gross_difference_s=blocked+overlap-seconds if valid else None,
                service_only_s=blocked-seconds if valid else None,
                with_setup_s=blocked+previous_setup-seconds-setup if valid else None,
                break_even_service_s=blocked,charged_overlap_s=overlap,
                query_setup_s=setup,previous_setup_s=previous_setup)


def summarize(plan):
    records=dict(fixed.metered(plan,ROOT))
    rows=[]
    for row in fixed.assess(plan,ROOT):
        k=row["group"]
        ep=BASE/k/"flexed"
        ref=plan["inputs"][k]
        r=records[k]
        if r["model"]!=plan["model"] or r["reasoning_effort"]!=plan["effort"]:
            raise ValueError("Model mismatch")
        intent=authorized_finish(ep,ref,r)
        valid=bool(intent and row["strict"])
        ps=ref["metadata"]["step"]
        original=lines(verified(ep)("private/robot/model_calls.jsonl"))[ps-1:]
        jobs,body,opened=clock_data(ep)
        if opened or len(original)!=2 or any(q.get("error") for q in original):
            raise ValueError("No intact service clocks")
        earlier=sum(sum(q["preparation_seconds"].values()) for q in original)
        measured=costs(row["original_blocked_s"],row["elapsed"],row["original_overlap_s"],
                       sum(r["preparation_seconds"].values()),earlier,valid)
        comparable={str(t):t-overlap_at(jobs[ps-1:],body,"flexed",t) for t in (3.5,6,9)}
        rows.append(dict(group=k,valid=row["valid"],paired_read=row["strict"],can_return=intent,
             usable=valid,seconds=row["elapsed"],error=row["error"],original_two_s=row["original_two_s"],
             predicted_guard_s=ref["forecast"]["gain_s"],predicted_mean_s=ref["forecast"]["mean_gain_s"],
             original_choice=ref["selection"],route=ref["route"],equal_service_s=comparable,**measured))
    viable=[v for v in rows if v["usable"]]
    def stats(k):
        values=[q[k] for q in viable]
        return dict(n=len(values),mean=mean(values),median=median(values),
                    min=min(values),max=max(values),shorter=sum(s>0 for s in values)) if values else None
    return dict(registration=digest(ROOT/"registration.json"),sends=len(rows),rows=rows,
          passed=len(viable),correct_fields=sum(v["valid"] for v in rows),
          not_dispatched=plan["order"][len(rows):],
          differences={k:stats(k) for k in ("gross_difference_s","service_only_s","with_setup_s")},
          scope="Only separately timed fixed images. Net changes hold path and successful return intent fixed. "
                "No physical arrival, no live controller result. Source-question and new service clocks differ.")


def verify(plan):
    result=summarize(plan)
    for row in result["rows"]:
        print(row["group"],row["valid"],row["can_return"],row["error"],
              *(round(row[k],3) if row[k] is not None else "-" for k in
                ("seconds","break_even_service_s","query_setup_s","service_only_s","with_setup_s")))
    if (ROOT/"summary.json").exists():
        if result!=read(ROOT/"summary.json"):
            raise ValueError("Changed grade")
    return result


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("register","run","settle","verify"))
    op=parser.parse_args().operation
    with (BASE/"service.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if op=="register":
            plan=register()
            ROOT.mkdir(exist_ok=False)
            write(ROOT/"registration.json",plan)
            if read(ROOT/"registration.json")!=plan:
                raise ValueError("Noncanonical registration")
            print("fixed",plan["order"],digest(ROOT/"registration.json"))
        else:
            plan=read(ROOT/"registration.json")
            if op=="run":
                run(plan)
            if op=="settle" and len(fixed.metered(plan,ROOT))!=plan["max_sends"]:
                raise ValueError("Read-only recovery expects every already sealed receipt")
            result=verify(plan)
            if op in ("run","settle") and (not result["not_dispatched"] or any(v["error"] for v in result["rows"])):
                write(ROOT/"summary.json",result)
            print("issued",result["sends"],"usable",result["passed"],"not sent",result["not_dispatched"])
