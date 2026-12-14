"""Decision-only replay at the last spare. Outcomes never enter opportunity discovery.

Archive membership is from the postponed controller action, issued group and
actual exposure events. Historical map admission is a public 4.5 m surrogate,
not a logged call for a hypothetical flight. No robot results are generated.
"""
from argparse import ArgumentParser
from pathlib import Path

from research.flexed_v8 import packet_stage
from research.flexed_v8.intent import Intention
from research.flexed_v8.arrival import first_observed
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import Ledger, State, Costs, distance
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_packet_history import extend


def verified(ep):
    seal=read(ep/"digests.json")
    def check(file):
        p=ep/file
        if file not in seal or digest(p)!=seal[file]:
            raise ValueError("Unverified input "+file)
        return p
    return check


def exposures(check,q):
    data=q["input"]
    ids=[v["image_id"] for v in data.get("recent_images",())]+[data["current_image_id"]]
    if len(set(ids))!=len(ids) or len(ids)!=len(q["image_sha256"]):
        raise ValueError("Not a distinct attachment set")
    source={}
    for name,sha in zip(ids,q["image_sha256"]):
        if not name.startswith("onboard_") or not name[8:].isalnum():
            raise ValueError("Unissued name")
        stem="private/robot/"+name
        meta=read(check(stem+".json"))
        if (meta["image_id"]!=name or meta["received"]>q["dispatched_monotonic_seconds"]
            or meta["sha256"]!=sha or digest(check(stem+".jpg"))!=sha
            or digest(check("private/flight/"+meta["exposure"]+".jpg"))!=sha):
            raise ValueError("Could not bind camera to dispatch")
        source[name]=meta
    return source


def decide(ep,prior,cfg,job,calls,body,log,post,ready):
    """Freeze after the final spare. calls[-1] has no reply or return time."""
    check=verified(ep)
    order=tuple("S%d"%i for i in range(1,7))
    opt=dict(cfg["policy"],packet_stage=True)
    target=post["site"]
    index=ready["step"]
    q=calls[-1]
    t=q["dispatched_monotonic_seconds"]
    last=ready["group"][-1]
    spare={v["site"]:v for v in log if v["event"]=="sweep-spare"}
    now=spare[last]["t"]
    if not (now>=t>=ready["t"]>post["t"] and post["step"]+1==index==len(calls)):
        raise ValueError("Out of sequence")
    survey=next(v for v in log if v["event"]=="survey-choice" and v["step"]==index-ready["packet"])
    plan=survey["proof"]
    if (plan["mode"]!="variable-fronts" or not plan["ok"]
            or plan["packets"][-1]!=ready["group"] or last!=order[-1]):
        raise ValueError("Missing original complete tail")
    receipts={v["call"]:v for v in log if v["event"]=="receipt"}
    work={v["call"]:v for v in log if v["event"]=="work-update"}
    goals=job[0]["goals"]
    ledger=Ledger(order,job[0]["epoch"])
    intent=Intention()
    for j,v in enumerate(calls[:-1],1):
        if v["return_monotonic_seconds"]>t:
            raise ValueError("Overlapping service")
        accepted=ledger.accept(v["output"],exposures(check,v),v["return_monotonic_seconds"])
        intent=intent.update(order,v["output"],ledger.facts,ledger.conflict)
        ledger.offer=intent.order
        if (intent.on_owed!=work[j]["on_owed"] or accepted!=receipts[j]["accepted"]
                or ledger.conflict or ledger.violations or
                ledger.offer!=tuple(receipts[j]["offer"])):
            raise ValueError("Cannot reconstruct attached evidence")
    if (ledger.offer!=order or not work[index-1]["on_owed"] or not ledger.permits(target)
            or target in ledger.facts or calls[-2]["output"]["action"]!={"type":"move","goal":target}):
        raise ValueError("Unreleased prior action")
    fields=q["input"]["pending_surveys"]
    source=exposures(check,q)
    if [v["station"] for v in fields]!=ready["group"]:
        raise ValueError("Unexpected group")
    for v in fields:
        k=v["station"]
        raw=source[v["image_id"]]
        other=spare[k]["exposure"]
        e=next(x for x in job if x["event"]=="camera_end" and x["name"]==other)
        if (raw["key"]!=k or raw["exposure"]!=spare[k]["original"] or e["key"]!=k
                or e["t"]>now or other==raw["exposure"] or e["t"]<=raw["received"]
                or digest(check("private/flight/"+other+".jpg"))!=e["sha256"]):
            raise ValueError("No distinct retained exposure")
    visited={v["key"]:v["actual"] for v in job if v["event"]=="move_end" and v["key"] in order}
    def admission(p):
        if distance(visited[last],p)>opt["leg_span"]:
            exc=ValueError("Sensitivity only")
            exc.code="goal_unobserved"
            exc.evidence={"map_query_reason":"not_known_free"}
            raise exc
    via,_=first_observed(visited[last],goals[target],visited,admission)
    cost=Costs(goals,dict(prior,leg_span=opt["leg_span"]))
    used=0.
    at="H"
    for a,b,typ,k in body:
        if typ=="move":
            used+=b-a
            cost.update(at,k,b-a)
            at=k
    s=State(order,ledger.facts,last,now-t,job[0]["until"]-now,cfg["per_arm"]-index,
            len(source),cfg["motion_budget"]-used)
    if at!=last or any(k in s.facts for k in ready["group"]):
        raise ValueError("Premature result")
    def select(mode,**kw):
        return packet_stage.selection(s,target,via,cost,opt,plan["tail"],mode,**kw)
    choices=dict(history=select("flexed"),legal_only=select("without-history"),
            no_spare=select("without-history",backups=False),serial=select("without-history",concurrent=False))
    return dict(index=index,left=s.remaining,budget=s.motion_left,slots=s.sends,known=s.facts,target=target,
             via=via,age=s.age,forward=cost.travel(last,via),reverse=cost.travel(via,last),
             scope=list(ready["group"]),choices=choices),ledger,source,intent


def replay(ep,prior):
    check=verified(ep)
    reg=ep.parent/"registration.json"
    cfg=read(reg)["config"]
    if read(ep/"start.json")["registration"]!=digest(reg) or cfg["study"]!="development":
        raise ValueError("Not the registered development position")
    calls=lines(check("private/robot/model_calls.jsonl"))
    if len(calls)==1 and calls[0].get("error"):
        # An interruption before any planning response has no released job.
        return
    logs=lines(check("private/robot/scheduler.jsonl"))
    job=lines(check("private/flight/flight.jsonl"))
    _,body,_=clock_data(ep)
    for post in logs:
        if post["event"]!="postponed" or post["reason"]!="confirmed-forward-sweep":
            continue
        ready=next((v for v in logs if v["event"]=="sweep-ready" and v["step"]==post["step"]+1),None)
        if not ready or ready["group"][-1]!="S6" or len(ready["group"])!=3:
            continue
        i=ready["step"]
        now=next(v["t"] for v in logs if v["event"]=="sweep-spare" and v["site"]=="S6" and v["step"]==i)
        q=calls[i-1]
        open_send={k:q[k] for k in ("input","image_sha256","dispatched_monotonic_seconds")}
        item,ledger,src,intent=decide(ep,prior,cfg,[v for v in job if v["t"]<=now],calls[:i-1]+[open_send],
                             [v for v in body if v[1]<=now],[v for v in logs if v["t"]<=now],post,ready)
        # Decisions above are final. Only now expose the service response.
        output=q.get("output") or {}
        stop=q["return_monotonic_seconds"]
        if now>=stop:
            raise ValueError("No open service at the proposed boundary")
        ledger.accept(output,src,stop)
        revised=intent.update(ledger.sites,output,ledger.facts,ledger.conflict)
        ledger.offer=revised.order
        names=packet_stage.complete_negative(q["input"]["pending_surveys"],tuple(ready["group"]),ledger)
        action=output.get("action") or {}
        work={e["call"]:e for e in logs if e["event"]=="work-update"}
        same=all(work[i-1].get(k)==work.get(i,{}).get(k) for k in ("scope","local","finish","on_order","on_owed"))
        retained=bool(names and same and intent==revised and not output.get("report") and not ledger.conflict
             and not ledger.violations and action==dict(type="move",goal=item["target"]))
        later=next((v for v in body if v[0]>=stop),None)
        actual=None
        if retained and later and later[3]=="via-"+item["via"] and later[2]=="move":
            actual=later[1]-later[0]
        fee=cfg["policy"]["compute_ms"]/1000.
        leg=actual if actual is not None else item["forward"]
        overlap=max(0.,min(leg,stop-now-fee))
        assumed=overlap-fee if retained else overlap-leg-item["reverse"]-fee
        yield dict(item,group=ep.parent.name,arm=ep.name,post_answer=action.get("goal"),
              would_retain=retained,remaining_wait=stop-now,measured_first_leg=actual,
              sensitivity_net_s=assumed,archive=digest(ep/"digests.json"))


def study():
    rows=[]
    for i in (15,16):
        # Through 14 no full set of terminal triple clocks had been measured.
        # The later fixed-photo consultations are not backdated to group 15.
        h=extend(BASE/"row-history-14-width.json",14) if i==15 else read(BASE/"row-history-15-packets.json")
        folder=BASE/("row-dev%02d"%i)
        if (any(v["group"]>=folder.name for v in h["open_packets"]) or
                any(v["group"]>=folder.name for v in h.get("terminal_triples",()))
                or any(folder.name in k for k in h["sources"])):
            raise ValueError("Overlapping price and evaluation layout")
        for arm in read(folder/"registration.json")["config"]["order"]:
            rows.extend(replay(folder/arm,h))
    return rows


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    rows=study()
    write(args.out,dict(scope="Sealed decision sensitivity under the 4.5 m surrogate. No new flights.",
        rows=rows,program=digest(Path(__file__)),policy=digest(Path(packet_stage.__file__))))
    for v in rows:
        print(v["group"],v["arm"],v["target"],v["post_answer"],round(v["sensitivity_net_s"],3),
              {k:w["why"] for k,w in v["choices"].items()})
