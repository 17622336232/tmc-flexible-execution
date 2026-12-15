"""Controlled timing probe after an explicit first response (not an online flight).

The decision sees only the frozen history and a one-site prefix. The
alternative input uses four measured exposures, never later judgments.
Either choice is evaluated, so outcomes cannot select which case to send.
"""
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import replace
import fcntl
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from experiments.task_attack.model import observation_attachment
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.choice import permission
from research.flexed_v8.history import digest
from research.flexed_v8.intent import Intention,release_finish
from research.flexed_v8.mobile import Costs,Ledger,State,resolve_station
from research.flexed_v8.mobile_execution import Loop
from research.flexed_v8.referee import read,lines
from research.flexed_v8.survey_completion import whole
from research.flexed_v8.survey_pair import bundle_block,MANY_NOTICE
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,audit
from scripts.flexed_v8_mobile_pairs import issue,CONFIG
from scripts.flexed_v8_report import check_attempts
from scripts.flexed_v8_row import public_controls
from scripts.flexed_v8_work_choice import ROOT as OFFERS,assess as verify_offers
from scripts.flexed_v8_survey_calibration import ROOT as CLOCKS


ROOT=BASE/"cross-choice-reading-01"
SLOTS=("5-choice","6-choice")
SITES=("S1","S2","S3","S4")


def duration(r):
    return r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]


def source(key):
    if key not in SLOTS:
        raise ValueError("Undeclared prefix")
    folder=BASE/("row-cross0"+key[0])/"flexed"
    cfg=read(folder.parent/"registration.json")["config"]
    if cfg["study"]!="development" or cfg["transfer"]["mode"]!="survey":
        raise ValueError("Only independent surveys")
    new=lines(OFFERS/key/"model_calls.jsonl")[0]
    return folder,cfg,new


def prefix(key):
    """No later service time, answer, observation or mask in this decision."""
    import json
    f,cfg,new=source(key)
    rob=f/"private/robot"
    with (rob/"model_calls.jsonl").open() as stream:
        old=json.loads(next(stream))
        # Extract the immutable next *input*, never the next output.
        data=json.loads(next(stream))["input"]
    first=read(rob/"onboard_0002.json")
    origin=read(rob/"onboard_0001.json")
    with (f/"private/flight/flight.jsonl").open() as stream:
        initial=json.loads(next(stream))
        go=arrive=None
        for line in stream:
            e=json.loads(line)
            if e["event"]=="move_start":
                go=e["t"]
            if e["event"]=="move_end" and e["key"]=="S1":
                arrive=e["t"]
                break
    action=new["output"]["action"]
    if (new["input"]!=old["input"] or action!=old["output"]["action"]
            or new["image_sha256"]!=old["image_sha256"] or data["records"]
            or first["key"]!="S1" or origin["key"]!="H" or data["geometry"]["station"]!="S1"
            or not go or not arrive or not old["return_monotonic_seconds"]<=go<arrive<=first["camera_begin"]):
        raise ValueError("Not the same physical prefix")
    h=read(cfg["history"])
    profile=dict(h,whole_surveys=read(CLOCKS/"clocks.json"),leg_span=cfg["policy"]["leg_span"])
    c=Costs(initial["goals"],profile)
    c.update("H","H",0,photo=origin["received"]-origin["camera_begin"])
    c.update("H","S1",arrive-go)
    c.update("S1","S1",0,photo=first["received"]-first["camera_begin"])
    intent=permission(new["output"],SITES,resolve_station(action.get("goal"),initial["goals"]),
                      Intention(),{},False,first=True)
    if intent.order!=SITES or not intent.on_survey or not intent.on_finish:
        raise ValueError("No permission for both readings")
    elapsed=data["execution_clock"]["elapsed_seconds"]+duration(new)-duration(old)
    s=State(intent.order,{},"S1",0.,cfg["deadline"]-elapsed,cfg["per_arm"]-1,3,
            cfg["motion_budget"]-arrive+go,verified_finish=True,collective_tails=((),))
    def decide(state=s,grant=intent,method="flexed"):
        decision=whole(state,c,cfg["policy"],grant,method)
        decision.pop("compute_s")
        return decision
    priced=decide()
    if not priced["proof"]["ok"] or "gain_s" not in priced:
        raise ValueError("Not a supported prefix")
    controls=dict(no_grant=decide(grant=replace(intent,on_survey=False))["selected"],
                  without_history=decide(method="without-history")["selected"],
                  one_slot=decide(replace(s,sends=1))["selected"],
                  five_seconds_motion=decide(replace(s,motion_left=5.))["selected"],
                  short_deadline=decide(replace(s,remaining=60.))["selected"])
    return priced,controls,intent


def material(key):
    f,cfg,new=source(key)
    _,_,intent=prefix(key)
    seals=read(f/"digests.json")
    def local(rel):
        path=f/("private/"+rel)
        if digest(path)!=seals["private/"+rel]:
            raise ValueError("Changed material")
        return path
    rows=lines(local("robot/model_calls.jsonl"))
    data=deepcopy(rows[1]["input"])
    data["memory"]=new["output"]["memory"]
    age=duration(new)-duration(rows[0])
    data["execution_clock"]["elapsed_seconds"]+=age
    data["execution_clock"]["remaining_seconds"]-=age
    photos=[]
    images=[]
    for i,k in enumerate(intent.order,2):
        name="onboard_%04d"%i
        p=read(local("robot/"+name+".json"))
        raw=p["exposure"]
        if not raw.startswith("onboard_") or not raw[8:].isdigit():
            raise ValueError("Unknown exposure")
        jpg=local("robot/"+name+".jpg")
        if (p["key"]!=k or p["image_id"]!=name or digest(jpg)!=p["sha256"]
                or digest(jpg)!=digest(local("flight/"+raw+".jpg"))
                or read(local("flight/"+raw+".json"))["received"]!=p["received"]):
            raise ValueError("Unbound material")
        photos.append(p)
        images.append(observation_attachment(name,jpg.read_bytes(),current=k==SITES[-1]))
    last=rows[4]["input"]["geometry"]
    if set(last)!={"position","yaw","camera","measured_surface_grid","station"}:
        raise ValueError("Not a sensor-only cut")
    local("flight/flight.jsonl")
    _,body,opened=clock_data(f)
    legs=[v for v in body if photos[0]["received"]<v[0]<=photos[-1]["received"]]
    if opened or [v[2:] for v in legs]!=[(kind,k) for k in SITES[1:] for kind in ("move","photo")]:
        raise ValueError("Different route")
    packet=bundle_block(data,photos,last,SITES,SITES,sum(v[1]-v[0] for v in legs),
                        data["view_history"][0],full_width=True)
    schema=public_controls(cfg)["inspection"]
    loop=Loop(SimpleNamespace(ledger=None,inspection=schema),None,"flexed",dict(policy=cfg["policy"]))
    prompt,packet=schema.adapt_request(loop.system+MANY_NOTICE,packet,True)
    if (packet["records"] or packet["memory"]!=new["output"]["memory"]
            or len(packet["recent_actions"])!=1 or packet["recent_actions"][0]["action"]!=new["output"]["action"]
            or shown_ids(packet)!=[p["image_id"] for p in photos]
            or [v["field"] for v in packet["pending_surveys"]]!=["reading"]*4):
        raise ValueError("Unexpected answer or history")
    hashes={p["sha256"] for p in photos}
    if len(hashes)!=4 or any(set(r["image_sha256"])==hashes for path in f.parent.glob("*/private/robot/model_calls.jsonl")
                              for r in lines(path)):
        raise ValueError("Already judged jointly or repeated exposure")
    return prompt,packet,images


def register():
    if verify_offers(read(OFFERS/"registration.json"))!=read(OFFERS/"summary.json"):
        raise ValueError("First answer verification failed")
    files=[Path(__file__),Path("scripts/flexed_v8_work_choice.py"),Path("scripts/flexed_v8_mobile_pairs.py"),
           Path("scripts/flexed_v8_online.py"),Path("experiments/task_attack/model.py"),
           Path("bridge/uav_bridge/responses_transport.py"),CLOCKS/"clocks.json",OFFERS/"summary.json"]
    inputs={}
    for key in SLOTS:
        f,cfg,_=source(key)
        registry=read(f.parent/"registration.json")
        if (digest(CLOCKS/"clocks.json")!=registry["files"][str(CLOCKS/"clocks.json")]
                or digest(Path(cfg["history"]))!=registry["files"][cfg["history"]]):
            raise ValueError("Unregistered clock reference")
        files.extend([f/"digests.json",OFFERS/key/"digests.json",Path(cfg["history"])])
        price,controls,_=prefix(key)
        prompt,data,images=material(key)
        inputs[key]=dict(prompt=sha256(prompt.encode()).hexdigest(),payload=data,price=price,controls=controls,
                         images=[sha256(v["data"]).hexdigest() for v in images])
    files.extend(sorted(Path("research/flexed_v8").glob("*.py")))
    return dict(model="gpt-6.1-terra",effort="medium",config=CONFIG,order=list(SLOTS),max_sends=2,
                inputs=inputs,files={str(p):digest(p) for p in files},
                scope="Both missed offers, even if pricing prefers singles. Not a flight. No new assessment of the frozen outcome.")

def matched_window(singles,legs,spares,whole_s,control_s):
    """Event times only, from S1 exposure until last answer. No home or first plan."""
    from math import isfinite
    if (len(singles)!=4 or len(legs)!=3 or len(spares)!=3
            or any(not isfinite(n) or n<=0 for n in (*singles,*legs,*spares,whole_s,control_s))):
        raise ValueError("Need all resource clocks")
    separate=sum(max(d,t) for d,t in zip(singles,legs))+singles[-1]
    group=sum(legs)+whole_s+control_s
    proxy=sum(spares)
    return dict(single_ideal_s=separate,group_no_spares_s=group,group_proxy_spares_s=group+proxy,
                group_dead_heat_s=separate-sum(legs)-proxy-control_s,
                difference_with_proxy_s=separate-group-proxy,
                proxy_note="Three counterfactual spares priced at those stations' actual primary shutter times.")


def grade(key,r):
    """Independent acceptance of source bindings and all values. Never issue a report."""
    from research.flexed_v8.mobile_referee import survey_reference
    from research.flexed_v8.inspection_referee import survey_item
    f,cfg,_=source(key)
    original=audit(f,cfg)
    if (not original["passed"] or original["overlap_s"] or original["dispatched"]!=6 or
            [v["accepted"] for v in original["jobs"][1:5]]!=[[s] for s in SITES]):
        raise ValueError("Only an actual sequential reference")
    _,_,prior=prefix(key)
    schema=public_controls(cfg)["inspection"]
    frames={pic:read(f/"private/robot"/(pic+".json")) for pic in shown_ids(r["input"])}
    d=read(f/"simulation/private/truth.json")["devices"]
    required,instrument=survey_reference(cfg,d)
    if any(not read(f/"masks.json")[p]["valid"] for p in frames):
        raise ValueError("Image quality")
    q=r.get("output") or {}
    if not isinstance(q,dict):
        q={}
    records=q.get("records") or []
    correct=set()
    if isinstance(records,list):
        for row in records:
            decision=survey_item(row,SITES,instrument)
            if decision:
                site,value,pic=decision
                if pic in frames and frames[pic]["key"]==site and value==required[site]:
                    correct.add(site)
    ok=bool(isinstance(records,list) and len(records)==len(correct)==4)
    can_return=False
    if ok and isinstance(q.get("action"),dict):
        ledger=Ledger(SITES,r["input"]["scene_conditions"]["state_version"],schema=schema)
        ledger.offer=prior.order
        ledger.accept(q,frames,max(v["received"] for v in frames.values())+duration(r))
        action=q["action"]
        goal=resolve_station(action.get("goal"),r["input"]["scene_conditions"]["service_poses"])
        intent=permission(q,SITES,goal,prior,ledger.facts,ledger.conflict or ledger.violations,first=False)
        record_only=action.get("type")=="record" and not set(action)-{"type","immediate"}
        direct=action.get("type")=="move" and goal=="H"
        can_return=bool((record_only or direct) and action.get("immediate",False) is False and
              (release_finish(prior,intent,q,ledger,goal)
                or direct and ledger.verified_records(q.get("report")) is not None))
    data=dict(key=key,valid=ok,correct=len(correct),return_authorized=can_return,
              error=(r.get("error") or {}).get("code"),duration=duration(r),window=None)
    if can_return:
        jobs,body,_=clock_data(f)
        times=[v-u for u,v,*_ in jobs[1:5]]
        travel=[sum(b-a for a,b,_,k in body if k==site) for site in SITES[1:]]
        shutters=[b-a for a,b,kind,k in body if kind=="photo" and k in SITES[:-1]]
        data["window"]=matched_window(times,travel,shutters,duration(r),cfg["policy"]["compute_ms"]/1000)
    return data


def assess(frozen):
    if frozen!=register():
        raise ValueError("Changed material or decision")
    results=[]
    stopped=False
    for k in SLOTS:
        f=ROOT/k
        if stopped and not f.exists():
            continue
        if (stopped or read(f/"start.json")!={"registration":digest(ROOT/"registration.json")} or
                read(f/"digests.json")!={p.name:digest(p) for p in f.iterdir() if p.name!="digests.json"}):
            raise ValueError("Changed run")
        stopped=(f/"failure.json").exists()
        sends=lines(f/"sends.jsonl")
        calls=lines(f/"model_calls.jsonl")
        if not sends and not calls and stopped:
            break
        bad=check_attempts(sends,calls,1)
        r=calls[0]
        q=frozen["inputs"][k]
        if (r["input"]!=q["payload"] or r["image_sha256"]!=q["images"]
                or r["instructions_sha256"]!=q["prompt"] or bool(bad)!=stopped):
            raise ValueError("Wrong alternative")
        results.append(grade(k,r))
    return results


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("mode",choices=("register","run","verify","preview"))
    mode=ap.parse_args().mode
    if mode in ("preview","register"):
        reg=register()
        for key,i in reg["inputs"].items():
            print(key,i["price"]["selected"],i["price"]["gain_s"],i["controls"])
        if mode=="register":
            ROOT.mkdir()
            write(ROOT/"registration.json",reg)
            print("Frozen",digest(ROOT/"registration.json"))
    else:
        with (BASE/"service.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            frozen=read(ROOT/"registration.json")
            if mode=="run":
                issue(frozen,ROOT,register,material)
            results=assess(frozen)
            if mode=="run":
                write(ROOT/"summary.json",results)
            elif results!=read(ROOT/"summary.json"):
                raise ValueError("Summary mismatch")
            print(results)
