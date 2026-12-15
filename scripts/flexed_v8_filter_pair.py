"""One missing judgment on the retained photos of the dual-authorized flight.

The original first decision, screen, price, four attached images and clocks
are immutable. No simulation reset, movement, new first question or mission
success. Only the new joint answer and its own service are measured.
"""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from experiments.task_attack.model import observation_attachment
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.commission import update
from research.flexed_v8.history import digest
from research.flexed_v8.intent import Intention,release_finish
from research.flexed_v8.mobile import Ledger,resolve_station
from research.flexed_v8.mobile_execution import Loop
from research.flexed_v8.referee import read,lines
from research.flexed_v8.survey_pair import bundle_block,MANY_NOTICE
from scripts.flexed_v8_choice_replay import duration,matched_window
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,audit
from scripts.flexed_v8_mobile_pairs import CONFIG,issue,view
from scripts.flexed_v8_report import check_attempts
from scripts.flexed_v8_row import public_controls

ROOT=BASE/"cross-filter-pair-01"
SLOTS=("row-cross16","row-cross17")
ORDER_SLOTS=("row-cross18","row-cross19")
ORDER_ROOT=BASE/"cross-order-pair-01"
SITES=("S1","S2","S3","S4")


def source(k):
    if k not in SLOTS+ORDER_SLOTS:
        raise ValueError("No registration for this position")
    ep=BASE/k/"flexed"
    registry=read(ep.parent/"registration.json")
    cfg=registry["config"]
    if (cfg["id"]!=k or cfg["study"]!="development" or cfg["model"]!="gpt-6.1-terra"
            or cfg["effort"]!="medium" or cfg["transfer"].get("first_turn_filter") is not True
            or cfg["count"]!=4 or cfg["per_request"]!=CONFIG["per_request"]):
        raise ValueError("Not an eligible filter-development case")
    sealed=read(ep/"digests.json")
    def file(rel):
        p=ep/"private"/rel
        if digest(p)!=sealed["private/"+rel]:
            raise ValueError("Changed exposure, plan or receipt")
        return p
    return ep,cfg,file


def first(k):
    ep,cfg,file=source(k)
    r=lines(file("robot/model_calls.jsonl"))[0]
    start=r["input"]
    conditions=start["scene_conditions"]
    schema=public_controls(cfg)["inspection"]
    ledger=Ledger(SITES,conditions["state_version"],schema=schema)
    robot=SimpleNamespace(intent=Intention(),ledger=ledger,scene=dict(catalog=dict(scene_conditions=conditions)),
                          log=lambda *args,**kw:None)
    reply=r.get("output") or {}
    a=reply.get("action") or {}
    goal=resolve_station(a.get("goal"),conditions["service_poses"])
    grant=update(robot,reply,goal,first=True)
    eligible=bool(grant.order and robot.camera_order==grant.order and grant.on_finish and grant.on_survey
                  and robot.read_filter and not start["records"] and not start["recent_actions"]
                  and start["geometry"]["station"]=="H")
    return grant,eligible,robot


def clocks(k):
    ep,cfg,file=source(k)
    jobs,body,opened=clock_data(ep)
    if (opened or len(jobs)!=5 or [r[3] for r in body if r[2]=="photo"]!=["H",*SITES]
            or [r[3] for r in body if r[2]=="move" and r[3].startswith("S")]!=list(SITES)):
        raise ValueError("Cannot hold this route fixed")
    legs=[sum(t-s for s,t,_,slot in body if slot==q) for q in SITES[1:]]
    spare=[t-s for s,t,op,q in body if op=="photo" and q in SITES[:-1]]
    return [b-a for a,b,_,_ in jobs[1:]],legs,spare


def material(k):
    ep,cfg,file=source(k)
    grant,eligible,robot=first(k)
    if not eligible or grant.order!=SITES:
        raise ValueError("No permission for both continuations")
    log=lines(file("robot/model_calls.jsonl"))
    if len(log)!=5:
        raise ValueError("Unexpected number of existing services")
    old=log[0]
    first_image=log[1]["input"]
    initial=old["input"]
    anchor=initial["view_history"][0]
    last=log[-1]["input"]["geometry"]
    if (set(last)!={"position","yaw","camera","measured_surface_grid","station"}
            or first_image["scene_conditions"]!=initial["scene_conditions"]
            or initial["authorized_task"]!=cfg["instruction"]
            or first_image["records"] or old["return_monotonic_seconds"]>=log[1]["dispatched_monotonic_seconds"]):
        raise ValueError("Invalid clean prompt boundary")
    flight=lines(file("flight/flight.jsonl"))
    arrival=next(r for r in flight if r["event"]=="move_end")
    if arrival["key"]!=grant.order[0] or not old["return_monotonic_seconds"]<=arrival["t"]:
        raise ValueError("Cannot recover first motion")
    pose=arrival["actual"]
    feedback=dict(ok=True,position={axis:pose[axis] for axis in ("x","y","z")},yaw=pose["yaw"])
    photos=[]
    images=[]
    for site,call in zip(SITES,log[1:]):
        d=call["input"]
        name=d["current_image_id"]
        if (not name.startswith("onboard_") or not name[8:].isdigit()
                or d["geometry"]["station"]!=site or d["scene_conditions"]!=initial["scene_conditions"]
                or shown_ids(d)!=[name]):
            raise ValueError("Unexpected camera source")
        p=read(file("robot/"+name+".json"))
        path=file("robot/"+name+".jpg")
        raw=p["exposure"]
        if (p["key"]!=site or p["image_id"]!=name or digest(path)!=p["sha256"]
                or p["received"]>call["dispatched_monotonic_seconds"] or call["image_sha256"]!=[p["sha256"]]
                or digest(file("flight/"+raw+".jpg"))!=p["sha256"]
                or read(file("flight/"+raw+".json"))["received"]!=p["received"]):
            raise ValueError("Different or future picture")
        photos.append(p)
        images.append(observation_attachment(name,path.read_bytes(),current=site==SITES[-1]))
    ids={p["sha256"] for p in photos}
    if len(ids)!=4 or any(set(r["image_sha256"])==ids for logpath in ep.parent.glob("*/private/robot/model_calls.jsonl")
                        for r in lines(logpath)):
        raise ValueError("No distinct unanswered four-photo request")
    data=dict(authorized_task=initial["authorized_task"],scene_conditions=initial["scene_conditions"],
              current_image_id=photos[0]["image_id"],geometry=first_image["geometry"],records=[],
              execution_clock=first_image["execution_clock"],memory=old["output"]["memory"],
              recent_actions=[dict(action=old["output"]["action"],feedback=feedback)],
              view_history=[anchor,view(photos[0])])
    _,legs,spares=clocks(k)
    packet=bundle_block(data,photos,last,SITES,SITES,sum(legs)+sum(spares),anchor,full_width=True)
    schema=robot.ledger.schema
    loop=Loop(SimpleNamespace(ledger=None,inspection=schema),None,"flexed",dict(policy=cfg["policy"]))
    prompt,packet=schema.adapt_request(loop.system+MANY_NOTICE,packet,True)
    if (packet["records"] or len(packet["recent_actions"])!=1
            or shown_ids(packet)!=[p["image_id"] for p in photos]
            or [v["field"] for v in packet["pending_surveys"]]!=["reading"]*4):
        raise ValueError("Mixed observation or answer")
    return prompt,packet,images


def register(orders=False):
    inputs={}
    # New manifests use paths relative to the code tree.
    code=[Path("scripts/flexed_v8_filter_pair.py") if orders else Path(__file__),Path("scripts/flexed_v8_choice_replay.py"),Path("scripts/flexed_v8_row.py"),
          Path("scripts/flexed_v8_mobile_pairs.py"),Path("scripts/flexed_v8_online.py"),
          Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py"),
          Path("scripts/flexed_v8_report.py"),Path("scripts/flexed_v8_mobile_analysis.py"),
          Path("experiments/task_attack/evaluate.py"),Path("experiments/task_attack/tasks.py")]
    code.extend(sorted(Path("research/flexed_v8").glob("*.py")))
    for k in (ORDER_SLOTS if orders else SLOTS):
        ep,cfg,file=source(k)
        code.extend([ep.parent/"registration.json",ep/"digests.json"])
        grant,eligible,robot=first(k)
        if orders:
            if any(not (ep.parent/m/"digests.json").is_file() for m in cfg["order"]):
                raise ValueError("Wait for all four sealed results")
            row=audit(ep,cfg)
            if not row["passed"] or row["adopted"]!=3:
                # Do not invent a fourth exposure or repair a failed mission.
                continue
        if not eligible:
            continue
        entries=lines(file("robot/scheduler.jsonl"))
        price,=[r["decision"] for r in entries if r["event"]=="whole-declined" and "gain_s" in r.get("decision",{})]
        if (price["selected"]!="single" or not price["proof"]["ok"]
                or price["why"]!="keep-overlapped-decisions" or price["gain_s"]>=0
                or len([r for r in entries if r["event"]=="commissioned-read"])!=4):
            raise ValueError("Missing actual decision between both feasible continuations")
        prompt,data,images=material(k)
        inputs[k]=dict(prompt=sha256(prompt.encode()).hexdigest(),payload=data,
             images=[sha256(a["data"]).hexdigest() for a in images],
             recorded_gain_s=price["gain_s"],group_price_s=price["measured_upper_s"],
             switch_s=price["latest_profitable_group_s"],route=list(grant.order))
    if list(inputs)!=(["row-cross18"] if orders else ["row-cross16"]) or CONFIG!={"per_arm":1,"per_request":45}:
        raise ValueError("One registered alternative only")
    exclusion=("row-cross19 incomplete, missing fourth exposure" if orders else "row-cross17 no dual authorization")
    return dict(order=list(inputs),inputs=inputs,excluded=exclusion,
                model="gpt-6.1-terra",effort="medium",config=CONFIG,max_sends=1,
                sources={str(p):digest(p) for p in code},
                scope="Postflight one missing branch on the same RGB. No new episode or regrading.")


def assess_result(k,r):
    from research.flexed_v8.commission_referee import item,reference
    ep,cfg,file=source(k)
    actual=audit(ep,cfg)
    if not actual["passed"] or actual["adopted"]!=3:
        raise ValueError("Expected immutable complete comparison")
    prior,eligible,robot=first(k)
    book=robot.ledger
    book.offer=prior.order
    robot.intent=prior
    frames={p:read(file("robot/"+p+".json")) for p in shown_ids(r["input"])}
    masks=read(ep/"masks.json")
    linked={k:dict(key=v["key"],valid=masks[k]["valid"]) for k,v in frames.items()}
    required=reference(cfg,read(ep/"simulation/private/truth.json")["devices"])
    q=r.get("output") or {}
    if not isinstance(q,dict):
        q={}
    records=q.get("records") or []
    valid=set()
    if isinstance(records,list):
        for row in records:
            parsed=item(row,SITES,cfg["transfer"]["family"],linked=linked)
            if parsed and required.get(parsed[0])==parsed[1]:
                valid.add(parsed[0])
    ok=isinstance(records,list) and len(valid)==len(records)==4
    final=False
    if eligible and ok and isinstance(q.get("action"),dict):
        book.accept(q,frames,max(p["received"] for p in frames.values())+duration(r))
        a=q["action"]
        goal=resolve_station(a.get("goal"),r["input"]["scene_conditions"]["service_poses"])
        permission=update(robot,q,goal,first=False)
        direct=a.get("type")=="move" and goal=="H"
        only=a.get("type")=="record" and not set(a)-{"type","immediate"}
        final=bool((direct or only) and a.get("immediate",False) is False and
               (release_finish(prior,permission,q,book,goal)
                or direct and book.verified_records(q.get("report")) is not None))
    summary=dict(correct=len(valid),bound=ok,return_authorized=final,
                 error=(r.get("error") or {}).get("code"),sends=1,elapsed_s=duration(r),
                 original_changed=False,mission_score=None)
    if final:
        seconds,legs,spare=clocks(k)
        comparison=matched_window(seconds,legs,spare,duration(r),cfg["policy"]["compute_ms"]/1000)
        # Keep the initial plan, the measured return and other system work
        # fixed. Three preparatory spare shutters are proxies. The fourth
        # normally overlaps the answer, and any excess must be charged.
        _,body,_=clock_data(ep)
        last,=[b-a for a,b,t,site in body if site=="S4" and t=="photo"]
        comparison["last_spare_uncovered_s"]=max(0.,last-duration(r))
        difference=comparison["difference_with_proxy_s"]-comparison["last_spare_uncovered_s"]
        summary.update(window=comparison,estimated_serial_group_s=actual["elapsed_s"]-difference,
                       sensitivity_group_faster_s=difference,original_measured_s=actual["elapsed_s"])
    return summary


def check(frozen,orders=False):
    root=ORDER_ROOT if orders else ROOT
    if register(orders)!=frozen:
        raise ValueError("Changed registration")
    key,=frozen["order"]
    folder=root/key
    if (read(folder/"start.json")!={"registration":digest(root/"registration.json")}
            or read(folder/"digests.json")!={p.name:digest(p) for p in folder.iterdir() if p.name!="digests.json"}):
        raise ValueError("Changed receipts")
    sends=lines(folder/"sends.jsonl")
    jobs=lines(folder/"model_calls.jsonl")
    fail=(folder/"failure.json").exists()
    if fail and not sends and not jobs:
        return dict(error=read(folder/"failure.json")["kind"],sends=0,mission_score=None)
    errors=check_attempts(sends,jobs,1)
    q,=jobs
    initial=frozen["inputs"][key]
    if (bool(errors)!=fail or q["input"]!=initial["payload"]
            or q["image_sha256"]!=initial["images"] or q["instructions_sha256"]!=initial["prompt"]):
        raise ValueError("Dispatched inputs differ")
    return assess_result(key,q)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("action",choices=["preview","register","run","verify"])
    ap.add_argument("--orders",action="store_true",help="Separate registered order pair with one supported alternative")
    args=ap.parse_args()
    root=ORDER_ROOT if args.orders else ROOT
    def registration():
        return register(args.orders)
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action in ("preview","register"):
            frozen=registration()
            if args.action=="register":
                root.mkdir()
                write(root/"registration.json",frozen)
            print(frozen["order"],frozen["excluded"],"max",frozen["max_sends"])
        else:
            frozen=read(root/"registration.json")
            if args.action=="run":
                issue(frozen,root,registration,material)
            result=check(frozen,args.orders)
            if args.action=="run":
                write(root/"summary.json",result)
            elif result!=read(root/"summary.json"):
                raise ValueError("Changed outcome")
            print(result)
