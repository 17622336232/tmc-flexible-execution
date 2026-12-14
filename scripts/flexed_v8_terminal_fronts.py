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


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","run","verify"))
    arg=p.parse_args()
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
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
