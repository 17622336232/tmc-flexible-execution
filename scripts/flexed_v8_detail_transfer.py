"""Forecast an unasked two-ID judgment and separately check same-photo controls.

The forecast reads only information already available when the first
close-up is ready. Direct passage and actual single-question waiting
are checked independently, after recording that prediction.
"""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from research.flexed_v8.detail_pair import select,route
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import State,Costs
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,overlap_at
from scripts import flexed_v8_detail_photos as fixed

CALIB=BASE/"row-detail-dev01"
EXTRA=BASE/"row-detail-dev02"
PAST=BASE/"row-history-13-contexta.json"
POLICY=Path("config/flexed_v8_mobile_14.json")


def from_first_closeup(ep,cost_history,*,omit_target,stress=False):
    group=ep.parent.name
    frozen=read(ep.parent/"registration.json")
    cfg=frozen["config"]
    seal=read(ep/"digests.json")
    def checked(path):
        if digest(path)!=seal[str(path.relative_to(ep))]:
            raise ValueError("Unsealed data")
        return path
    if (read(checked(ep/"start.json"))["registration"]!=digest(ep.parent/"registration.json")
            or cfg["id"]!=group or cfg["count"]!=6 or cfg["study"]!="development"
            or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"):
        raise ValueError("Protocol mismatch")
    root=ep/"private/robot"
    selected=None
    for i,line in enumerate(checked(root/"model_calls.jsonl").open(),1):
        # Deliberately decode only the question. The target model response,
        # its service time and every later turn are unavailable to selection.
        req=json.loads(line.split(', "output":',1)[0].split(', "error":',1)[0]+"}")
        data=req["input"]
        if data["geometry"]["station"].startswith("D"):
            selected=i
            break
    if not selected or data.get("pending_details") or data.get("pending_recheck"):
        return None
    previous=None
    for event in map(json.loads,checked(root/"scheduler.jsonl").open()):
        if event["event"]=="receipt" and event["call"]==i-1:
            previous=event
            break
    if (not previous or previous.get("conflict") or previous.get("violations")
            or not previous.get("offer") or len(previous["remaining"])!=2
            or not all(k.startswith("D") for k in previous["remaining"])):
        return None
    at=data["geometry"]["station"]
    meta=read(checked(root/(data["current_image_id"]+".json")))
    if (meta["key"]!=at or meta["sha256"]!=req["image_sha256"][-1] or
            digest(checked(root/(data["current_image_id"]+".jpg")))!=meta["sha256"]):
        raise ValueError("Unconfirmed current exposure")
    scope=tuple(previous["offer"])
    known={}
    for row in data["records"]:
        k=row.get("object_id")
        if k not in scope:
            continue
        value=row.get("facts",{}).get("cracked")
        if type(value) is bool:
            if k in known and known[k]!=value:
                raise ValueError("Inconsistent record")
            known[k]=value
    if (set(known)!=set(scope) or {"D"+k[1:] for k,v in known.items() if v}!=set(previous["remaining"])):
        return None
    opt=dict(read(POLICY)["policy"],detail_latency_stress=stress)
    live=read(cfg["history"])
    if digest(Path(cfg["history"]))!=frozen["files"][cfg["history"]]:
        raise ValueError("Historical source changed")
    # Keep deployment-time motion, camera and setup costs. Only the historical
    # service pool for the retrospective cross-check can come from later groups.
    if omit_target:
        snapshot=read(cost_history)
        release=[r["group"] for r in read(CALIB/"summary.json")]
        h=dict(live,mobile=[v for v in snapshot["mobile"] if v["block"].split("/")[0]!=group],
               released_detail_pairs=[v for v in snapshot["released_detail_pairs"] if release[v["group"]]!=group])
    else:
        if Path(cfg["history"])!=cost_history:
            raise ValueError("Need exactly the prospective profile")
        h=live
    last="H"
    motion=0.
    start=None
    physical=ep/"private/flight"
    for e in map(json.loads,checked(physical/"flight.jsonl").open()):
        if e["event"]=="start":
            price=Costs(e["goals"],dict(h,leg_span=opt["leg_span"]))
            end=e["until"]
        if e["event"]=="move_start":
            mark=e["t"]
            if start is None:
                start=mark
        if e["event"]=="move_end":
            motion+=e["t"]-mark
            if e["key"] in price.goals:
                price.update(last,e["key"],e["t"]-start)
                last=e["key"]
                start=None
        if e["event"]=="camera_end":
            frame=read(checked(physical/(e["name"]+".json")))
            price.update(last,last,0.,frame["received"]-frame["camera_begin"])
            if e["name"]==meta["exposure"]:
                break
    else:
        raise ValueError("First closeup not acquired")
    cut=max(e["t"],previous["t"])
    if cut>req["dispatched_monotonic_seconds"] or last!=at or start is not None:
        raise ValueError("Missing arrival before judgment")
    s=State(scope,known,at,0.,end-cut,cfg["per_arm"]-i+1,3,cfg["motion_budget"]-motion)
    if set(route(s))!=set(previous["remaining"]):
        return None
    current=select(s,price,opt,"flexed")
    constant=select(s,price,opt,"without-history")
    for v in (current,constant):
        if v["why"]=="calculation-limit":
            raise ValueError("Unsupported computation cutoff")
        v.pop("compute_s")
    first,second=route(s)
    return dict(group=group,arm=ep.name,step=i,first=first,second=second,
                time_s=s.remaining,motion_s=s.motion_left,sends=s.sends,
                conditional=current,fixed=constant,adjacent=abs(int(first[1:])-int(second[1:]))==1,
                joint_service_history=[v["duration"] for v in h["released_detail_pairs"]],
                retrospective=omit_target,fee=opt["compute_ms"]/1000.,seal=digest(ep/"digests.json"))


def observed_route(ep,proposal):
    # Do not confuse a nominal spacing with an actually admitted direct hop.
    steps,body,open_action=clock_data(ep)
    i=proposal["step"]
    part=[r for r in steps if r[3] in (i,i+1)]
    if len(part)!=2:
        return dict(direct=False,why="no-second-observation")
    first,second=part
    transit=[r for r in body if r[0]>=first[0] and r[1]<=second[0]]
    shape=[v[2:] for v in transit]
    immediate=shape==[("move",proposal["second"]),("photo",proposal["second"])]
    success=not any(q.get("error") for q in lines(ep/"private/robot/model_calls.jsonl")[i-1:i+1])
    total=sum(b-a for a,b,*_ in part)
    overlap=overlap_at(part,body,ep.name)
    value=dict(direct=immediate,completed_questions=success,service_s=total,overlap_s=overlap,
               blocked_s=total-overlap,motion_and_photo_s=sum(r[1]-r[0] for r in transit),actions=shape)
    if immediate and success and proposal["joint_service_history"]:
        gains=[total-overlap-q-proposal["fee"] for q in proposal["joint_service_history"]]
        value.update(fixed_prefix_range_s=[min(gains),max(gains)],break_even_s=total-overlap-proposal["fee"])
    return value


def candidates(*,stress=False):
    # All subsequently sealed ordinary six-bay layouts, with the matching
    # evidence protocol. Never inspect grading data or require prior success.
    current=[]
    for number in (12,13,14):
        folder=BASE/("row-dev%02d"%number)
        cfg=read(folder/"registration.json")["config"]
        for arm in cfg["order"]:
            if arm in ("typefly","srdrone","original"):
                continue
            ep=folder/arm
            p=from_first_closeup(ep,Path(cfg["history"]),omit_target=False,stress=stress)
            if p:
                current.append(dict(proposal=p,observed=observed_route(ep,p)))
    return current


def screen(*,stress=False):
    old=[]
    checks=fixed.assess(read(CALIB/"registration.json"))
    if checks!=read(CALIB/"summary.json"):
        raise ValueError("Historical calibration changed")
    for r in checks:
        ep=BASE/r["group"]/"flexed"
        p=from_first_closeup(ep,PAST,omit_target=True,stress=stress)
        obs=observed_route(ep,p)
        if not r["strict"] or abs(obs["blocked_s"]-r["original_blocked_s"])>1e-6:
            raise ValueError("Unpaired historical clock")
        old.append(dict(proposal=p,observed=obs,same_photos_s=r["conditional_saving_s"]))
    current=candidates(stress=stress)
    direct=[r for r in old if r["observed"]["direct"]]
    measured={}
    for key in ("single","fixed","conditional","adjacent"):
        decisions=[False if key=="single" else r["proposal"]["adjacent"] if key=="adjacent"
                   else r["proposal"][key]["selected"]=="combine" for r in direct]
        measured[key]=dict(fired=sum(decisions),gross_s=mean(row["same_photos_s"]*int(yes)
                                    for row,yes in zip(direct,decisions)),
            charged_s=mean(row["same_photos_s"]*int(yes)-(0. if key=="single" else row["proposal"]["fee"])
                                for row,yes in zip(direct,decisions)))
    return dict(historical=old,screened=current,direct_only=measured,history=digest(PAST),
        scope="Prospective clocks on the last three layouts, earlier fixed pairs use other layouts retrospectively. "
        "Eligibility additionally needs direct passage. No current joint receipt or causal mission gain is implied.")
def register():
    # Choose the sole observed direct pair by capability, not by estimated
    # gain, controller name, actual response speed, or strict grade.
    rows=candidates()
    direct=[v for v in rows if v["observed"]["direct"]]
    if len(direct)!=1:
        raise ValueError("Registration is for one new supported pair")
    x=direct[0]
    pred=x["proposal"]
    group,arm=pred["group"],pred["arm"]
    ep=BASE/group/arm
    prompt,data,images,metadata=fixed.binding(group,arm,native_config=True)
    exposed=[sha256(row["data"]).hexdigest() for row in images]
    spec=dict(arm=arm,receipts=pred["seal"],prompt=sha256(prompt.encode()).hexdigest(),
              payload=data,metadata=metadata,images=exposed)
    past=read(CALIB/"registration.json")
    old={tuple(v["images"][-2:]) for v in past["inputs"].values()}
    text=list(v["station"] for v in data["pending_details"])
    if (tuple(exposed[-2:]) in old or not all(metadata["separate_releases"]) or
            metadata["step"]!=pred["step"] or text!=[pred["first"],pred["second"]] or
            any("asset_id" in v.get("facts",{}) for v in data["records"]) or
            abs(metadata["physical_s"]-x["observed"]["motion_and_photo_s"])>1e-6):
        raise ValueError("Unsupported target pair")
    # No target answer, action or actual latency may be fed to the new request.
    raw=(ep/"private/robot/model_calls.jsonl").read_text().splitlines()
    lines_before=raw[:pred["step"]-1]
    for line in lines_before:
        q=json.loads(line)
        if any("asset_id" in v.get("facts",{}) for v in q["output"].get("records",())):
            raise ValueError("Prior target answer")
    source=json.loads(raw[pred["step"]-1].split(', "output":',1)[0].split(', "error":',1)[0]+"}")
    if source["instructions_sha256"]!=sha256(prompt[:-len(fixed.NOTICE)].encode()).hexdigest():
        raise ValueError("Controller interface differs")
    for key in ("records","memory","recent_actions","authorized_task","scene_conditions"):
        if data[key]!=source["input"][key]:
            raise ValueError("History crosses the first launch boundary")
    if any(q.get("input",{}).get("pending_details") and q["image_sha256"][-2:]==exposed[-2:]
            for q in lines(ep/"private/robot/model_calls.jsonl")):
        raise ValueError("No redispatch of a prior paired request")
    files=[Path(__file__),Path(fixed.__file__),POLICY,PAST,Path("scripts/flexed_v8_online.py"),
           Path("scripts/flexed_v8_mobile_analysis.py"),Path("scripts/flexed_v8_mobile_pairs.py"),
           Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py")]
    files+=sorted(Path("research/flexed_v8").glob("*.py"))
    return dict(order=[group],inputs={group:spec},prediction=pred,
                model="gpt-6.1-terra",effort="medium",config=fixed.CONFIG,max_sends=1,
                blocked_old=x["observed"]["blocked_s"],break_even_s=x["observed"]["break_even_s"],
                files={str(p):digest(p) for p in files},scope="One already-authorized fixed pair. "
                "Use complete two-field binding and the original strict independent checks. "
                "Deduct 40ms even for a correct pair. Return action checked separately. "
                "Not an additional flight or an unseen evaluation.")


def ask(reg):
    if (reg!=register() or (EXTRA/"summary.json").exists() or fixed.metered(reg,EXTRA)):
        raise ValueError("Prior request or changed registration")
    group,=reg["order"]
    arm=reg["inputs"][group]["arm"]
    prompt,data,images,_=fixed.binding(group,arm,native_config=True)
    path=EXTRA/group
    path.mkdir(exist_ok=False)
    write(path/"start.json",dict(registration=digest(EXTRA/"registration.json")))
    try:
        fixed.client(path,reg["config"]).request(prompt,data,images)
    except Exception as error:
        write(path/"failure.json",dict(kind=type(error).__name__,code=getattr(error,"code",None)))
    write(path/"digests.json",{f.name:digest(f) for f in path.iterdir() if f.is_file()})


def verify(reg):
    response,=fixed.assess(reg,EXTRA)
    (group,q),=fixed.metered(reg,EXTRA)
    out=q.get("output") or {}
    action=out.get("action") or {}
    home=(action.get("type")=="move" and action.get("goal") in
        ("H",q["input"]["scene_conditions"]["service_poses"]["H"]))
    response.update(return_requested=home,elapsed_with_budget_s=response["elapsed"]+reg["prediction"]["fee"],
          net_if_fixed_continuation_s=(response["conditional_saving_s"]-reg["prediction"]["fee"]
                                  if response["strict"] and home else None),
          predicted_gain_s=reg["prediction"]["conditional"].get("value",{}).get("gain_s"),
          predeclared_break_even_s=reg["break_even_s"],arm=reg["inputs"][group]["arm"])
    return response


def reconsider():
    """Hold all old pricing inputs fixed. Never retrain from the new answer."""
    original=screen(stress=False)
    guarded=screen(stress=True)
    z=read(EXTRA/"registration.json")
    completion=verify(z)
    if completion!=read(EXTRA/"summary.json"):
        raise ValueError("Changed joint answer grade")
    def four(table):
        data=[]
        for v in table["historical"]+table["screened"]:
            if not v["observed"]["direct"]:
                continue
            p=v["proposal"]
            if p["group"]==completion["group"]:
                if p["arm"]!=completion["arm"] or p["joint_service_history"]!=z["prediction"]["joint_service_history"]:
                    raise ValueError("Changed pricing data")
                gain=completion["conditional_saving_s"] if completion["return_requested"] else None
            else:
                gain=v["same_photos_s"]
            data.append(dict(group=p["group"],arm=p["arm"],choice=p["conditional"]["selected"],
                    gate=p["conditional"]["value"],allowed=p["conditional"]["proof"],
                    paired_opportunity_s=gain,fee=p["fee"],adjacent=p["adjacent"]))
        return data
    old,new=four(original),four(guarded)
    if len(old)!=4 or len(new)!=4 or any(v["allowed"]!=w["allowed"] or
            v["group"]!=w["group"] or v["gate"]["mean_gain_s"]!=w["gate"]["mean_gain_s"] or
            v["gate"]["onset_stress_s"]!=w["gate"]["onset_stress_s"] for v,w in zip(old,new)):
        raise ValueError("Incomparable decision points")
    costs={}
    for name in ("single","combine","adjacent","old","stress"):
        source=old if name=="old" else new
        saved=[]
        for v in source:
            yes=dict(single=False,combine=True,adjacent=v["adjacent"],old=v["choice"]=="combine",
                     stress=v["choice"]=="combine")[name]
            if v["paired_opportunity_s"] is None:
                raise ValueError("No supported downstream action")
            saved.append(v["paired_opportunity_s"]*int(yes)-(0 if name=="single" else v["fee"]))
        costs[name]=dict(net_s=saved,mean_s=mean(saved))
    return dict(old=old,new=new,totals=costs,assay=digest(EXTRA/"summary.json"),
        scope="Only observed direct image pairs. Four fixed-image comparisons. The fourth prompted the revision. "
        "Other-layout data postdates three older decisions. No online, unseen or individual causal claim.")


def extend(source,out):
    """Independent update for later tasks. Do not change registered inputs."""
    from scripts.flexed_v8_report import check_attempts
    if out.exists():
        raise ValueError("Existing profile")
    spec=read(EXTRA/"registration.json")
    response=verify(spec)
    h=read(source)
    rows=h["released_detail_pairs"]
    if (read(EXTRA/"summary.json")!=response or len(rows)!=len(read(CALIB/"summary.json"))
            or [v["duration"] for v in rows]!=spec["prediction"]["joint_service_history"]
            or any(v["group"]==response["group"] for v in read(CALIB/"summary.json"))):
        raise ValueError("Repeated, mixed or incomplete evidence")
    q=EXTRA/response["group"]
    check_attempts(lines(q/"sends.jsonl"),lines(q/"model_calls.jsonl"),1)
    h["sources"].update({str(p):digest(p) for p in
        (source,EXTRA/"registration.json",EXTRA/"summary.json",q/"digests.json")})
    rows.append(dict(group=len(rows),duration=response["elapsed"],ok=response["strict"] and response["return_requested"]))
    h["scope"]+=" One more closed fixed-photo two-ID return judgment, outside mobile success rates."
    write(out,h)
    print("Terminal two-ID calibration",len(rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("action",choices=("screen","register","ask","verify","compare","extend"))
    p.add_argument("--out",type=Path)
    p.add_argument("--prior",type=Path)
    a=p.parse_args()
    if a.action=="extend":
        if not a.prior or not a.out:
            p.error("Need a prior and a new file")
        extend(a.prior,a.out)
    elif a.action=="compare":
        if not a.out or a.out.exists():
            p.error("Need a new output file")
        results=reconsider()
        write(a.out,results)
        print({k:round(v["mean_s"],4) for k,v in results["totals"].items()})
    elif a.action=="screen":
        if not a.out or a.out.exists():
            p.error("Need a new output file")
        table=screen()
        write(a.out,table)
        print(table["direct_only"])
    else:
        with (BASE/"service.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            manifest=EXTRA/"registration.json"
            if a.action=="register":
                spec=register()
                EXTRA.mkdir(exist_ok=False)
                write(manifest,spec)
                print(spec["order"],spec["max_sends"],spec["break_even_s"],digest(manifest))
            else:
                spec=read(manifest)
                if a.action=="ask":
                    ask(spec)
                result=verify(spec)
                final=EXTRA/"summary.json"
                if not final.exists():
                    write(final,result)
                if read(final)!=result:
                    raise ValueError("Fixed result changed")
                print(result)
