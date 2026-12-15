"""One frozen final-three check per previously unused eligible photo set."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from research.flexed_v8.history import digest
from research.flexed_v8.mobile_execution import Loop
from research.flexed_v8.referee import read,lines
from research.flexed_v8.survey_pair import MANY_NOTICE
from scripts import flexed_v8_front_photos as front
from scripts import flexed_v8_mobile_pairs as fixed
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data

ROOT=BASE/"row-tail-dev01"
COHORT=tuple("row-dev%02d"%n for n in range(6,16))
CONFIG=Path("config/flexed_v8_mobile_15.json")


def previous():
    registered=read(front.ROOT/"registration.json")
    if len(list(fixed.verify_registration(registered,front.ROOT)))!=len(registered["order"]):
        raise ValueError("Incomplete prior calibration")
    used={tuple(r["images"][1:]) for r in registered["inputs"].values()}
    # Never request a combination that has already appeared in an online
    # or fixed survey. Original single-question clocks are outcomes only.
    for g in COHORT:
        cfg=read(BASE/g/"registration.json")["config"]
        for method in cfg["order"]:
            ep=BASE/g/method
            p=ep/"private/robot/model_calls.jsonl"
            if not p.exists():
                continue
            if digest(p)!=read(ep/"digests.json")["private/robot/model_calls.jsonl"]:
                raise ValueError("Changed exposure history")
            for row in lines(p):
                imgs=row["image_sha256"]
                if len(imgs)==4 and len(row["input"].get("pending_surveys") or [])==3:
                    used.add(tuple(imgs[-3:]))
    return used


def candidates():
    prior=previous()
    cfg=read(CONFIG)
    out={}
    reasons={}
    for g in COHORT:
        option=front.materials(g,COHORT).get(3)
        if not option:
            reasons[g]="no-matching-authorization-and-contiguous-photos"
            continue
        _,data,images=option
        keys=tuple(sha256(v["data"]).hexdigest() for v in images[1:])
        if keys in prior:
            reasons[g]="prior-identical-triplet"
            continue
        if len(keys)!=3 or len(set(keys))!=3 or [v["station"] for v in data["pending_surveys"]]!=["S4","S5","S6"]:
            raise ValueError("Unsupported first view")
        # The same current prompt in all four checks. Do not use the
        # source protocol to grant any additional right.
        out[g]=(Loop(SimpleNamespace(ledger=None),BASE/g/"flexed/private/robot","flexed",cfg).system+MANY_NOTICE,
                data,images)
        prior.add(keys)
    return out,reasons


def register():
    out,reasons=candidates()
    if len(out)!=4:
        raise ValueError("Unexpected number of unused eligible blocks")
    files=[Path(__file__),Path(fixed.__file__),Path(front.__file__),CONFIG,
        front.ROOT/"registration.json",Path("scripts/flexed_v8_online.py"),
        Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py")]
    files+=sorted(Path("research/flexed_v8").glob("*.py"))
    inputs={g:dict(source=digest(BASE/g/"flexed"/"digests.json"),
             prompt=sha256(prompt.encode()).hexdigest(),payload=data,
             images=[sha256(v["data"]).hexdigest() for v in images]) for g,(prompt,data,images) in out.items()}
    return dict(config=fixed.CONFIG,model="gpt-6.1-terra",effort="medium",order=list(out),inputs=inputs,
           max_sends=len(out),excluded=reasons,files={str(p):digest(p) for p in files},
           scope="Only previously unasked final-three photographs of S4,S5,S6. Fresh question, no ID, no flight.",
           analysis="Measure all, including outages. For complete matched singles compare their critical service "
               "against physical acquisition plus final read and 160 ms. Also charge two extra shutter costs "
               "before asking and overlap the final spare. Separate clocks from flight and continuation claims. "
               "No finite successful comparison if the original or new request failed.")


def compare(item):
    group=item["pair"]
    ep=BASE/group/"flexed"
    calls=lines(ep/"private/robot/model_calls.jsonl")
    jobs,body,_=clock_data(ep)
    single=jobs[4:7]
    times=[b-a for a,b,_,_ in single]
    if (len(times)!=3 or [v["input"]["geometry"]["station"] for v in calls[4:7]]!=["S4","S5","S6"]):
        raise ValueError("Mismatched donor")
    start,end=single[0][0],single[-1][1]
    control=[(z-t,site,kind) for t,z,kind,site in body if start<=t<end and site in ("S5","S6")]
    if [(k,j) for _,k,j in control]!=[(k,j) for k in ("S5","S6") for j in ("move","photo")]:
        raise ValueError("Missing flight or shutter")
    physical=sum(t for t,_,_ in control)
    spare=[z-t for t,z,kind,k in body if k in ("S4","S5","S6") and kind=="photo" and z<=end]
    if len(spare)!=3:
        raise ValueError("No unique photo clock")
    credit=sum(max(0.,min(z,end)-max(t,start)) for t,z,_,k in body if k.startswith(("D","via-")))
    failures=[(r.get("error") or {}).get("code") for r in calls[4:7]]
    result=dict(item,single_calls=times,single_failed=failures,physical=physical,
        prior_window=end-start,credit=credit,extra_shutter_cost_sensitivity=spare,
        no_spares_gain=None,charged_gain=None)
    if not any(failures) and item["strict"]:
        left=end-start-credit-physical-.16
        result.update(no_spares_gain=left-item["elapsed"],
            charged_gain=left-sum(spare[:2])-max(spare[2],item["elapsed"]))
    return result


SHORT=BASE/"row-tail-dev02"
ORDINARY=BASE/"row-dev22"
ARMS=("flexed","common")


def isolated_request(payload):
    """Restrict the authorized state to front one and three unseen fields."""
    keys=("S2","S3","S4")
    fields=payload["pending_surveys"]
    history=payload["view_history"]
    shown=[p["image_id"] for p in payload["recent_images"]]+[payload["current_image_id"]]
    rows=payload["records"]
    if (len(fields)!=3 or tuple(v["station"] for v in fields)!=keys
            or any(v["field"]!="cracked" or set(v)!={"station","image_id","field"} for v in fields)
            or [v["image_id"] for v in fields]!=shown[1:] or len(set(shown))!=4
            or len(history)!=5 or len(set(v["image_id"] for v in history))!=5
            or [v["image_id"] for v in history[2:]]!=shown[1:]
            or history[0]["image_id"]!=shown[0] or len(rows)!=1 or rows[0]["object_id"]!="S1"
            or set(rows[0]["facts"])!={"cracked"} or type(rows[0]["facts"]["cracked"]) is not bool
            or rows[0]["evidence_image_id"]!=history[1]["image_id"]
            or payload["memory"] or payload["geometry"]["station"]!=keys[-1]
            or [r["action"] for r in payload["recent_actions"]]!=[
                dict(type="move",goal=k) for k in ("S1","S2")]
            or payload.get("pending_details") or payload.get("pending_recheck")):
        raise ValueError("Cannot isolate the authorized three-front question")


def short_materials(arm):
    if arm not in ARMS:
        raise ValueError("Unknown source")
    p=ORDINARY/arm
    payloads=front.materials(ORDINARY.name,(ORDINARY.name,),arm=arm,count=4,offsets=(1,))
    if list(payloads)!=[1]:
        raise ValueError("Require both signed, consecutive, freshly acquired photo sets")
    prompt,payload,images=payloads[1]
    isolated_request(payload)
    if len(images)!=4 or not prompt.endswith(MANY_NOTICE):
        raise ValueError("Unexpected request size or prompt")
    # Same system instructions with only the existing three-image notice.
    from scripts.flexed_v8_packet_replay import verified
    log=verified(p)("private/robot/model_calls.jsonl")
    import json
    with log.open() as handle:
        headers=[json.loads(next(handle).split(', "output":',1)[0]+"}") for _ in range(3)]
    prologue=sha256(prompt[:-len(MANY_NOTICE)].encode()).hexdigest()
    if (any(r["instructions_sha256"]!=prologue for r in headers)
            or payload["authorized_task"]!=headers[0]["input"]["authorized_task"]
            or any(payload[k]!=headers[2]["input"][k] for k in ("records","recent_actions","memory"))
            or headers[2]["input"]["current_image_id"]!=payload["pending_surveys"][0]["image_id"]):
        raise ValueError("Unmatched ordinary interface or history")
    return prompt,payload,images


def short_register():
    # De-duplicate against every previous mobile or fixed development request.
    # No trigger label, time or downstream result is used to select the pair.
    old=set()
    for path in BASE.glob("row-*/**/model_calls.jsonl"):
        if SHORT in path.parents:
            continue
        for v in lines(path):
            ids=v.get("image_sha256") or []
            if len(ids)>=3 and v.get("input",{}).get("pending_surveys"):
                old.add(frozenset(ids[-3:]))
    inputs={}
    for arm in ARMS:
        prompt,payload,images=short_materials(arm)
        stamps=[sha256(v["data"]).hexdigest() for v in images]
        group=frozenset(stamps[1:])
        if len(group)!=3 or group in old:
            raise ValueError("Stop before a repeated photographic comparison")
        old.add(group)
        inputs[arm]=dict(source=digest(ORDINARY/arm/"digests.json"),payload=payload,
                       prompt=sha256(prompt.encode()).hexdigest(),images=stamps)
    files=[Path(__file__),Path(fixed.__file__),Path(front.__file__),ORDINARY/"registration.json",
           Path("scripts/flexed_v8_online.py"),Path("scripts/flexed_v8_packet_replay.py"),
           Path("scripts/flexed_v8_mobile_analysis.py"),Path("scripts/flexed_v8_report.py"),
           Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py")]
    files+=sorted(Path("research/flexed_v8").glob("*.py"))
    return dict(config=fixed.CONFIG,model="gpt-6.1-terra",effort="medium",order=list(ARMS),ordinary_group=ORDINARY.name,
        max_sends=len(ARMS),files={str(p):digest(p) for p in files},inputs=inputs,
        scope="All compatible ordinary four-bay photo sets with the same S1 receipt interface. "
              "One H image and S2, S3, S4 photos. No later semantic information. No movement or ID.",
        analysis="Count all failures. Require three exact bound readings and separately check the agreed next move. "
                 "From S2 availability compare the observed remaining window to two legs and a triple. "
                 "Report zero overhead and an additional two spare exposures, terminal spare overlapping service, "
                 "plus 160 ms. Keep the initial one-plus-three bound separate. "
                 "New request cost, not an observed route or counterfactual completion.")


def short_compare(item,receipt):
    """After sealing only. A missing agreement is not a continuation."""
    from scripts.flexed_v8_mobile_analysis import audit
    ep=ORDINARY/item["pair"]
    cfg=read(ORDINARY/"registration.json")["config"]
    summary=audit(ep,cfg)
    jobs,body,open_body=clock_data(ep)
    if not summary["passed"] or open_body or len(jobs)!=6:
        raise ValueError("Unmatched control")
    action=(receipt.get("output") or {}).get("action") or {}
    approach,=[v for v in body if v[2]=="move" and v[3].startswith("D")]
    when=approach[0]
    target=approach[-1]
    from research.flexed_v8.mobile import resolve_station
    goals=receipt["input"]["scene_conditions"]["service_poses"]
    same=(item["strict"] and action.get("type")=="move" and resolve_station(action.get("goal"),goals)==target
          and action.get("immediate",False) is False and not set(action)-{"type","goal","immediate"})
    spots=[x["station"] for x in receipt["input"]["pending_surveys"]]
    if (jobs[2][0]<jobs[1][1] or any(z[0]>=z[1] for z in jobs)
            or len(spots)!=3 or not jobs[4][0]<when<jobs[5][0]):
        raise ValueError("Different phase boundaries")
    moves=[(u-t,site,k) for t,u,k,site in body if jobs[1][0]<=t<when]
    if ([(site,k) for _,site,k in moves]!=[(v,k) for v in spots for k in ("move","photo")]
            or target[1:] not in [s[1:] for s in spots]):
        raise ValueError("Need a new release in the terminal group")
    advance=when-jobs[2][0]
    must=sum(t for t,site,k in moves if site!="S2")
    spare=[t for t,site,k in moves if k=="photo"]
    full=when-max(jobs[1][1],jobs[1][0]+sum(t for t,_,_ in moves))
    elapsed=item["elapsed"]
    cutoff=advance-must
    setup=sum(receipt.get("preparation_seconds",{}).values())
    return dict(item,agreement=same,original_window=advance,body_s=must,spare_s=spare,
        from_first_limit=full,from_second_limit=cutoff,preparation_s=setup,
        no_spares_s=cutoff-elapsed if same else None,whole_prefix_s=full-elapsed if same else None,
        extra_charged_s=cutoff-sum(spare[:2])-max(elapsed,spare[2])-.16-setup if same else None)


def short_experiment(action):
    f=SHORT/"registration.json"
    if action=="register":
        spec=short_register()
        SHORT.mkdir(exist_ok=False)
        write(f,spec)
        print(spec["order"],spec["max_sends"],digest(f))
        return
    spec=read(f)
    if spec.get("order")!=list(ARMS) or spec.get("ordinary_group")!=ORDINARY.name:
        raise ValueError("Changed eligible archive")
    if action=="run":
        fixed.issue(spec,root=SHORT,register=short_register,source=short_materials)
    complete=dict(fixed.verify_registration(spec,SHORT))
    results=[short_compare(v,complete[v["pair"]]) for v in fixed.assess(spec,SHORT)]
    if action=="run":
        write(SHORT/"summary.json",results)
    elif results!=read(SHORT/"summary.json"):
        raise ValueError("Short photo assessment changed")
    for row in results:
        print(row["pair"],row["strict"],row["agreement"],row["valid"],row["error"],
              row["elapsed"],row["from_second_limit"],row["no_spares_s"],row["extra_charged_s"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","run","verify"))
    p.add_argument("--four",action="store_true",help="Matched four-bay final packet")
    arg=p.parse_args()
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if arg.four:
            short_experiment(arg.action)
            raise SystemExit
        f=ROOT/"registration.json"
        if arg.action=="register":
            spec=register()
            ROOT.mkdir(exist_ok=False)
            write(f,spec)
            print(spec["order"],spec["excluded"],spec["max_sends"],digest(f))
        else:
            spec=read(f)
            if arg.action=="run":
                items,_=candidates()
                fixed.issue(spec,root=ROOT,register=register,source=items.__getitem__)
            result=[compare(v) for v in fixed.assess(spec,ROOT)]
            if arg.action=="run":
                write(ROOT/"summary.json",result)
            elif result!=read(ROOT/"summary.json"):
                raise ValueError("Calibration changed")
            for v in result:
                print(v["pair"],v["strict"],v["valid"],round(v["elapsed"],3),v["error"],v["charged_gain"])
