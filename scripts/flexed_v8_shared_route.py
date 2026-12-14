"""Build earlier single-ID response evidence and exercise the shared leg.

No new requests or target labels. Historical examples characterize a
same-grant reply after full survey when multiple other visits were due.
They are not actual shared-leg trials or observations of route feasibility.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8 import shared_transit as common
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_packet_replay import verified
from scripts.flexed_v8_report import check_attempts
from scripts.flexed_v8_same_grant import Corridor
from scripts.flexed_v8_sweep_lab import Respond,trial


def allows(x):
    return all(x.get(v) is True for v in ("on_owed","many_order","on_order"))


def observe(ep,cfg,sources):
    track=verified(ep)
    def bound(name):
        path=track("private/robot/"+name+".jsonl")
        sources[str(path)]=digest(path)
        return lines(path)
    calls=bound("model_calls")
    check_attempts(bound("sends"),calls,cfg["per_arm"])
    events=bound("scheduler")
    previous={e["call"]:e for e in events if e["event"]=="receipt"}
    grant={e["call"]:e for e in events if e["event"]=="work-update"}
    for i,q in enumerate(calls,1):
        before=previous.get(i-1,{})
        permit=grant.get(i-1,{})
        todo=before.get("remaining") or []
        data=q["input"]
        here=data["geometry"]["station"]
        if (here not in todo or not 3<=len(todo)<=6 or len(todo)!=len(set(todo))
                or not all(k.startswith("D") for k in todo) or not allows(permit)
                or not permit.get("scope") or permit["scope"]!=before.get("offer")
                or before.get("violations") or before.get("conflict")
                or any(data.get(k) for k in ("pending_recheck","pending_details","pending_surveys"))):
            continue
        t=q["dispatched_monotonic_seconds"]
        end=q["return_monotonic_seconds"]
        if not max(before["t"],permit["t"])<=t<end:
            raise ValueError("Previous return unavailable")
        code=(q.get("error") or {}).get("code")
        if q.get("error") and code not in ("network_error","timeout"):
            raise ValueError("Unsupported service failure")
        after=previous.get(i,{})
        live=grant.get(i,{})
        reply=q.get("output") or {}
        action=reply.get("action") or {}
        goal=action.get("goal")
        answered=[r for r in reply.get("records",[]) if r.get("object_id")=="S"+here[1:] and
                  r.get("evidence_image_id")==data["current_image_id"] and
                  isinstance(r.get("facts",{}).get("asset_id"),str)]
        follows=(here in after.get("accepted",[]) and len(answered)==1 and allows(live)
                and live.get("scope")==permit["scope"] and not reply.get("report")
                and not after["conflict"] and not after["violations"] and action.get("type")=="move"
                and goal in todo and goal!=here and goal in after["remaining"])
        from_outer=here==max(todo)
        next_outer=goal==max(k for k in todo if k!=here)
        yield dict(group=ep.parent.name,arm=ep.name,call=i,count=len(todo),images=len(q["image_sha256"]),
                   from_outer=from_outer,continues_in_order=bool(follows and next_outer),
                   duration=end-t,status=code or ("continue" if follows else "restore"))


def enrich(history,through):
    if not 4<=through<=99:
        raise ValueError("Unsupported history interval")
    h=read(history)
    if "many_read_updates" in h:
        raise ValueError("Repeated enrichment")
    sources=h["sources"]
    sources[str(history)]=digest(history)
    rows=[]
    seeds=set()
    for n in range(4,through+1):
        base=BASE/("row-pressure%02d"%n)
        f=base/"registration.json"
        cfg=read(f)["config"]
        if (cfg["id"]!=base.name or not cfg["policy"].get("many_order")
                or not cfg["policy"].get("released_order") or cfg["model"]!="gpt-6.1-terra"
                or cfg["effort"]!="medium" or cfg["study"]!="development" or cfg["seed"] in seeds):
            raise ValueError("Unmatched historical context")
        seeds.add(cfg["seed"])
        sources[str(f)]=digest(f)
        for arm in cfg["order"]:
            ep=base/arm
            seal=ep/"digests.json"
            if not seal.exists() or read(verified(ep)("start.json"))["registration"]!=digest(f):
                raise ValueError("Open or changed development block")
            if arm in ("original","typefly","srdrone","without-many-order"):
                continue
            sources[str(seal)]=digest(seal)
            rows.extend(observe(ep,cfg,sources))
    h["many_read_updates"]=rows
    h["scope"]+=" Only conditional current-image acceptance and immediate previously authorized move after single ID reads. No layout incidence, device labels or recognition results from the referee."
    return h
def add_directions(h):
    """Reuse actuation times only, with one vote per directed measurement.

    The prior motion panel is now development calibration. Do not give
    this policy credit on the calibration panel as an independent test.
    """
    from scripts.flexed_v8_pricing_checks import load,ROOT
    reg,edges=load(ROOT)
    if len(edges)!=42 or reg["history"] not in h["sources"].values():
        raise ValueError("Unmatched empirical motion input")
    for n in ("summary.json","registration.json"):
        h["sources"][str(ROOT/n)]=digest(ROOT/n)
    for k in reg["tours"]:
        path=ROOT/k/"directions.json"
        h["sources"][str(path)]=digest(path)
    for (u,v),d in edges.items():
        cell=h["release_routes"]["6"].setdefault(u+">"+v,dict(n=0,groups=0,failed=0))
        cost=d["elapsed"]
        cell.update(min=min(cell.get("min",cost),cost),max=max(cell.get("max",cost),cost),
               n=cell["n"]+1,groups=cell["groups"]+1)
    h["scope"]+=" Also contains earlier measured leg times. No probe acceptance or true work labels transferred."
    return h


def exercise(h,policy,mode,case):
    """Natural command interface with controlled releases and timing only."""
    class Map(Corridor):
        def query(self,p):
            if case=="one-direct" and self.active=="D6" and p==self.goals["D1"]:
                return None
            return super().query(p)

    class Actor(Respond):
        def __init__(self,*args):
            super().__init__(*args)
            if case!="absent":
                self.scope.update(on_order="any_released")
            self.first=True

        def request(self,prompt,data,images):
            at=data["geometry"]["station"]
            pending=self.first and at=="D6"
            self.delay=.055 if pending and case!="finished" else 0.
            ans=super().request(prompt,data,images)
            if pending:
                self.first=False
                if case=="different":
                    ans["action"]=dict(type="move",goal="D1")
                if case=="cancel":
                    ans["work"]=dict(self.scope,on_order="cancel")
                if case=="cancel-return":
                    ans["work"]=dict(self.scope,on_owed="cancel")
                if case=="miss-then-move":
                    ans["action"]=dict(type="move",goal="D3")
            return ans

    old=common.shared
    def late(*args):
        link=old(*args)
        if case=="overrun":
            sleep(.046)
        return link
    prior=h
    if case in ("reversals","unsupported"):
        prior=dict(h,many_read_updates=[] if case=="unsupported" else
                    [dict(row,status="restore") for row in h.get("many_read_updates",())])
    options=dict(policy,shared_transit=case!="off",service_envelope=True)
    missing=("D6",) if case in ("miss","miss-then-move") else ()
    with patch.object(common,"shared",late):
        data=trial(prior,bits=(True,False,True,False,False,True),method=mode,
                   missed=missing,actor_type=Actor,flight_type=Map,**options)
    return dict(mode=mode,case=case,completed=data["complete"],fields=data["records"],
                route=data["order"],calls=data["dispatches"],photos=data["photos"],
                events=data["shared"],questions=data["questions"])


def controls(h,opt):
    cases=("off","continue","different","one-direct","absent","cancel","cancel-return","miss",
           "miss-then-move","finished","overrun","reversals","unsupported")
    return [exercise(h,opt,m,c) for c in cases for m in ("flexed","without-history")]


def validate(log,times,body,cfg,g,receipts,calls,begin):
    """Independent trace checks. Do not award a waypoint as a photograph."""
    from itertools import permutations
    from research.flexed_v8.inbound import hops
    from research.flexed_v8.mobile import resolve_station
    def group(event):
        rows=[z for z in log if z["event"]==event]
        d={z["step"]:z for z in rows}
        if len(d)!=len(rows):
            raise ValueError("Twice at the same service")
        return d
    launches=group("common-route-start")
    onward=group("common-route-continued")
    reset=group("common-route-restore")
    restore=group("common-route-restored")
    ended=group("common-route-end")
    choices=group("common-route-choice")
    grants={v["call"]:v for v in log if v["event"]=="work-update"}
    if ((set(onward)|set(reset)|set(restore)|set(ended))-set(launches) or set(onward)&set(reset)
            or set(restore)-set(reset)):
        raise ValueError("Orphan or double branch")
    out=[]
    opt=cfg["policy"]
    for i,cmd in launches.items():
        source,via,members=cmd["at"],cmd["via"],cmd["members"]
        q=calls[i-1]
        before=receipts[i-1]
        a,z=times[i]
        p=choices[i]
        proof=p["proof"]
        at=cmd["t"]
        if (not opt.get("shared_transit") or not opt.get("many_order") or not allows(grants[i-1])
              or not a<=at<z or at-a>opt["compute_ms"]/1000.+.002
              or not before["t"]<=a<=p["t"]<=at or grants[i-1]["t"]>a or not 2<=len(members)<=5
              or not all(k.startswith("D") for k in members+[source]) or via not in before["offer"]
              or set(members+[source])!=set(before["remaining"]) or len(members)+1!=len(set(before["remaining"]))
              or p["at"]!=source or p["via"]!=via or p["members"]!=members or cmd["initial"] not in members
              or p["selected"]!="transit" or not proof["ok"] or q["input"]["geometry"]["station"]!=source
              or any(q["input"].get(k) for k in ("pending_surveys","pending_details","pending_recheck"))
              or [x["goal"] for x in p["probes"]]!=members
              or any(x["first"]!=via or not a<=x["t"]<=p["t"] for x in p["probes"])
              or not any(k=="photo" and name==via and u<=a for l,u,k,name in body)):
            raise ValueError("Missing shared flight authority or contemporaneous route checks")
        move,photo,service,home,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
        for name,undo in (("continue",False),("restore",True)):
            first=source if undo else via
            tail=max(sum(hops(x,y) for x,y in zip([first]+list(order),order)) for order in permutations(members))
            legs=1+tail+(hops(via,source) if undo else 0)
            sends=len(members)+4+int(undo)
            sec=(max(service-p["age"],move+c)+c+(legs-1)*(move+c)+sends*(service+photo+2*c)+home+2*c)
            b=proof["branches"][name]
            if (b["sends"]!=sends or abs(b["seconds"]-sec)>1e-6 or abs(b["motion"]-legs*move-home)>1e-6
                    or any(b[k]>proof[k] for k in ("sends","seconds","motion"))):
                raise ValueError("Inadequate joint continuation")
        used=sum(y-x for x,y,k,_ in body if k=="move" and y<=at)
        if (proof["sends"]>cfg["per_arm"]-i or proof["seconds"]>=begin+cfg["deadline"]-at
                or proof["motion"]>=cfg["motion_budget"]-used):
            raise ValueError("Unfunded flight, request or time")
        leg=next((v for v in body if v[0]>=at),None)
        if not leg or leg[2:]!=("move","via-"+via):
            if not leg and not g["strict"]:
                continue
            raise ValueError("Shared waypoint missing")
        if g["strict"] and (i not in ended or i not in onward and i not in restore):
            raise ValueError("Unsettled flight")
        if i not in onward and i not in reset:
            continue
        chosen=onward.get(i) or reset[i]
        mark=chosen["t"]
        if (i not in ended or not leg[1]<=ended[i]["t"]<=mark or mark<z or chosen["via"]!=via
                or ended[i]["via"]!=via or [v for v in body if v[1]>a and v[0]<mark]!=[leg]):
            raise ValueError("Additional physical work before the response and choice")
        def reach(target):
            for l,u,kind,k in body:
                if l<mark:
                    continue
                if kind=="move" and k.startswith("via-") and k[4:] in before["offer"]:
                    continue
                if (kind,k)!=("move",target):
                    raise ValueError("Different first physical target after a branch")
                return u
            if g["strict"]:
                raise ValueError("No actual arrival after a branch")
        goal=None
        delivered=False
        if i in onward:
            c=onward[i]
            goal=c["target"]
            answer=(q.get("output") or {}).get("action") or {}
            named=resolve_station(answer.get("goal"),q["input"]["scene_conditions"]["service_poses"])
            if (answer.get("type")!="move" or named!=goal or goal not in members or not allows(grants[i])
                    or source not in receipts[i]["accepted"] or goal not in receipts[i]["remaining"]
                    or c["source"]!=q["input"]["current_image_id"] or c["t"]<max(z,leg[1])):
                raise ValueError("Continuation without an actual bound answer")
            reached=reach(goal)
            capture=next((v for v in body if reached and v[0]>=reached),None)
            if capture and capture[2:]!=("photo",goal):
                raise ValueError("Movement or photograph before the commanded observation")
            if not capture and g["strict"]:
                raise ValueError("Missing target photograph")
            current=g["evidence"].get(source,{})
            following=g["evidence"].get(goal,{})
            delivered=bool(g["strict"] and current.get("source")==c["source"] and current.get("call")==i
                  and following.get("call",0)>i and capture and following.get("camera")==capture[0]
                  and leg[0]<z)
        if i in restore:
            reached=reach(source)
            if (reset[i]["origin"]!=source or restore[i]["origin"]!=source or reached is None
                    or reached>restore[i]["t"] or any(reached<=v[0]<restore[i]["t"] for v in body)):
                raise ValueError("Unverified restoration")
        out.append(dict(call=i,via=via,source=source,target=goal,reverted=i in restore,delivered=delivered,
                        overlap_s=max(0.,min(leg[1],z)-leg[0])))
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--initial",type=Path,required=True)
    p.add_argument("--through",type=int,required=True)
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--motion-times",action="store_true")
    args=p.parse_args()
    h=enrich(args.initial,args.through)
    if args.motion_times:
        h=add_directions(h)
    opt=read(args.policy)["policy"]
    args.out.mkdir(exist_ok=False)
    write(args.out/"previous.json",h)
    print(Counter((v["group"],v["status"]) for v in h["many_read_updates"]),flush=True)
    data=controls(h,opt)
    write(args.out/"controls.json",dict(rows=data,history=digest(args.out/"previous.json"),
          source=digest(Path(__file__)),code=digest(Path(common.__file__)),policy=digest(args.policy),
          scope="Synthetic role changes and poses. No additional online observations. "
                "History contains earlier, different single reads. Not a test of new deployment latency."))
    for d in data:
        print(d["mode"],d["case"],d["completed"],d["calls"],d["photos"],
              [e.get("why") or e["event"] for e in d["events"]])
