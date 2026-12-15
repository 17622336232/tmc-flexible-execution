"""Compare four decisions on each identical signed first-photo prefix.

No request or simulator. Later actions are opened by a separate validation
function only after the counterfactual choices have been made. The actual
route remains the only measured outcome for each prefix.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

from research.flexed_v8.frontier_batches import propose
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import State,Costs
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_release_order import events
from scripts.flexed_v8_mobile_analysis import BASE,audit


def checked_grants(raw,grant,order):
    """Only rights explicitly offered in the first response, before any S read."""
    from research.flexed_v8.intent import Intention
    offer=Intention().update(tuple(order),raw,{},False)
    if (not offer.order or offer.order!=tuple(order) or
            any(grant.get(key,False) is not getattr(offer,attr)
                for key,attr in (("local","on_record"),("finish","on_finish"),
                                 ("on_owed","on_owed"),("on_order","on_order"))
                if key in grant)):
        raise ValueError("Opening work does not match the witnessed permissions")
    return offer


def projection(d):
    proof=d["proof"]
    return dict(widths=[len(v) for v in proof.get("packets",[])],selected=d["selected"],
                why=d["why"],seconds=proof.get("seconds"),motion=proof.get("motion"),
                queries=proof.get("sends"),gain=(d.get("value") or {}).get("gain_s"),
                estimates=[dict(widths=q["widths"],gain_s=q["gain_s"],ideal_s=q["ideal_s"],
                         shared_s=q["shared_s"],risk_delta=q["risk_delta"]) for q in d.get("estimates",[])])


def ordinary_start(state,costs,options,allowed):
    """Same unobserved front, immediately after paying the actual job slot."""
    from research.flexed_v8.mobile import select
    if len(state.order)<2 or not options.get("inbound_recourse"):
        return {}
    pending=replace(state,sends=state.sends-1,images=2)
    result={}
    for method in ("prefetch","flexed"):
        row=select(pending,costs,options,method,can_defer=allowed)
        result[method]={k:row[k] for k in ("selected","why","target","proof") if k in row}
    return result


def prices(state,costs,options,allowed):
    rules={}
    for key,method,changes in (
         ("flexed","flexed",{}),("without-history","without-history",{}),
         ("without-ordered","flexed",dict(ordered_services=False)),
         ("early-group","without-history",dict(earliest_group=True))):
        value=propose(state,costs,dict(options,**changes),method,allowed)
        rules[key]=projection(value)
    return rules


def first(ep,manifest,h,*,recover=False):
    def signed(p):
        if digest(p)!=seals[str(p.relative_to(ep))]:
            raise ValueError("Input no longer sealed")
        return p
    seals=read(ep/"digests.json")
    cfg=manifest["config"]
    base=ep/"private/robot"
    if (read(signed(ep/"start.json"))["registration"]!=digest(ep.parent/"registration.json")):
        raise ValueError("Different controller registration")
    outcome=dict(method=ep.name,seals=digest(ep/"digests.json"))
    call=next(events(signed(base/"model_calls.jsonl")),None)
    if not call or call.get("error"):
        return dict(outcome,supported=False,why="no-initial-reply")
    raw=call["output"]
    data=call["input"]
    if (data["geometry"]["station"]!="H" or raw.get("report") or raw.get("records")
            or (raw.get("action") or {}).get("type")!="move"):
        return dict(outcome,supported=False,why="different-task-choice")
    grant=receipt=None
    for e in events(signed(base/"scheduler.jsonl")):
        if e["event"]=="work-update":
            grant=e
        if e["event"]=="receipt":
            receipt=e
            break
    if (not receipt or not grant or receipt["call"]!=1 or grant["call"]!=1
            or receipt["violations"] or receipt["conflict"] or receipt["accepted"]
            or not receipt["offer"] or receipt["offer"]!=receipt["remaining"]):
        return dict(outcome,supported=False,why="no-scope")
    order=tuple(receipt["offer"])
    if receipt["t"]<call["return_monotonic_seconds"]:
        raise ValueError("Receipt before controller release")
    f=events(signed(ep/"private/flight/flight.jsonl"))
    start=next(f)
    goals=start["goals"]
    opt=cfg["policy"]
    if recover:
        opt=dict(opt,recover_while_reading=True)
    costs=Costs(goals,dict(h,leg_span=opt["leg_span"]))
    motion=0.
    opened=None
    at="H"
    photo=None
    for e in f:
        if e["event"] in ("camera_start","move_start"):
            opened=e
        if e["event"]=="move_end":
            if (e["key"]!=order[0] or at!="H" or not opened or opened["t"]<receipt["t"]):
                return dict(outcome,supported=False,why="different-approach")
            motion=e["t"]-opened["t"]
            costs.update(at,e["key"],motion)
            at=e["key"]
        if e["event"]=="camera_end":
            if e["key"]!=at:
                raise ValueError("Different service pose")
            meta=read(signed(ep/"private/flight"/(e["name"]+".json")))
            if (meta["sha256"]!=e["sha256"] or meta["epoch"]!=start["epoch"]
                    or digest(signed(ep/"private/flight"/(e["name"]+".jpg")))!=e["sha256"]):
                raise ValueError("Image or epoch changed")
            costs.update(at,at,0.,photo=meta["received"]-meta["camera_begin"])
            if at!="H":
                photo=e
                break
    if not photo:
        return dict(outcome,supported=False,why="no-image")
    state=State(order,{},at,0.,start["until"]-photo["t"],cfg["per_arm"]-1,3,
         cfg["motion_budget"]-motion,verified_finish=grant["finish"],
         local_detail=bool(opt.get("standing_offer") and opt.get("unique_closeup") and grant.get("local")))
    if (photo["t"]<receipt["t"] or grant["on_owed"]!=((raw.get("work") or {}).get("on_owed")=="on_return")):
        raise ValueError("Cannot derive authorization from this prefix")
    granted=checked_grants(raw,grant,order)
    if opt.get("recover_while_reading") and granted.on_order and granted.on_owed:
        state=replace(state,retry_window=True)
    decision=prices(state,costs,opt,grant["on_owed"])
    return dict(outcome,supported=True,system=call["instructions_sha256"],start_s=photo["t"]-start["t"],
            authorization=grant["on_owed"],on_order=grant.get("on_order",False),at=at,
            local_detail=state.local_detail,finish=granted.on_finish,order=list(order),
            pair=granted.on_pair,pair_leg=granted.on_pair_leg,
            after_dispatch=ordinary_start(state,costs,opt,granted.on_owed),
            remaining=state.remaining,slots=state.sends,motion=state.motion_left,decisions=decision)


def validation(ep,choices):
    if not choices["supported"]:
        return
    choice=choices["decisions"].get(ep.name)
    if not choice:
        return
    e=next((r for r in events(ep/"private/robot/scheduler.jsonl") if r["event"]=="survey-choice"),None)
    if not e:
        choices.update(check="no-attempt")
        return
    live=[len(g) for g in e.get("proof",{}).get("packets",())]
    if e.get("proof",{}).get("mode")!="variable-fronts":
        live=[]
    choices.update(actual_group=live,expected_group=choice["widths"],check="match" if choice["widths"]==live
                   else "different",actual_reason=e["why"],feasible=e.get("proof",{}).get("ok"))


def run(group):
    root=BASE/group
    manifest=read(root/"registration.json")
    cfg=manifest["config"]
    history=Path(cfg["history"])
    if manifest["files"][str(history)]!=digest(history) or not cfg["policy"].get("ordered_services"):
        raise ValueError("Missing preregistered pricing file")
    h=read(history)
    if any(row["group"]>=group for row in h["ordered_fronts"]):
        raise ValueError("Current data cannot be used to decide the first exposure")
    positions=[]
    for tag in cfg["order"]:
        ep=root/tag
        if tag not in ("flexed","prefetch","without-history","early-group","without-ordered"):
            continue
        if not (ep/"digests.json").is_file():
            raise ValueError("Only complete registered comparisons")
        positions.append(first(ep,manifest,h))
    for row in positions:
        ep=root/row["method"]
        audit(ep,cfg)
        validation(ep,row)
    return dict(group=group,script=digest(Path(__file__)),prior=digest(history),positions=positions,
                support="Decisions at matched first photographs only. No counterfactual online task times.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("--out",type=Path,required=True)
    opt=p.parse_args()
    value=run(opt.group)
    write(opt.out,value)
    for r in value["positions"]:
        print(r["method"],r.get("authorization"),r.get("check",r.get("why")),
              {k:v["widths"] for k,v in r.get("decisions",{}).items()})
