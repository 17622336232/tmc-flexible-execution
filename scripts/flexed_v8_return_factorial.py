"""Cross mid-survey progress with both legal first IDs at matched prices.

Separate mechanical calibration. Use only the postponed, source-bound
development case. No model is constructed and there is no simulated grade.
"""
from argparse import ArgumentParser
import fcntl
from itertools import product
from pathlib import Path
from random import Random

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_choice_points import available
from scripts.flexed_v8_rejoin_motion import one,verify
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_diagnostics import write

ROOT=BASE/"row-d17-motion-01"
STOPS=("wait","short","across")


def design():
    folder=BASE/"row-dev17"
    reg=folder/"registration.json"
    data=read(reg)
    cfg=data["config"]
    ep=folder/"without-history"
    source=verified(ep)
    info=available(ep)
    if (cfg.get("calibration_cracks") is not None or info["reason"]!="authorized"
            or not info["same_grant"] or not info["order_granted"] or not info["return_granted"]
            or info["actual_at"]!="S4" or info["width"]!=3 or info["call"]!=3):
        raise ValueError("No qualified, explicitly granted two-way comparison")
    seq=lines(source("private/robot/model_calls.jsonl"))
    journal=lines(source("private/robot/scheduler.jsonl"))
    published=lines(source("private/flight/flight.jsonl"))
    proposal=info["suggested"]
    postponed,=[r for r in journal if r["event"]=="postponed" and r["step"]==2]
    reference,=[r for r in journal if r["event"]=="sweep-spare" and r["site"]=="S6" and r["step"]==3]
    stage,=[r for r in journal if r["event"]=="packet-stage-continued" and r["step"]==3]
    last=seq[2]
    other,=[k for k in info["due"] if k!=proposal]
    dates={k:q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]
           for q in seq[3:] for k in [q["input"]["geometry"]["station"]]}
    remaining=last["return_monotonic_seconds"]-reference["t"]
    if (len(seq)!=5 or any(q.get("error") for q in seq) or set(dates)!={proposal,other}
          or not all(0<v<45 for v in list(dates.values())+[remaining])
          or postponed["site"]!=proposal or stage["added"]!=[other] or stage["via"]!="S4"
          or set(stage["owed"])!=set(dates) or seq[4]["output"]["action"]["goal"]!="H"
          or seq[2]["output"]["action"]!={"type":"move","goal":proposal}
          or seq[1]["output"]["action"]!={"type":"move","goal":proposal}):
        raise ValueError("Different disclosed actions/clock")
    for q in seq[3:]:
        current=q["input"]["current_image_id"]
        photo=exposures(source,q)[current]
        if (photo["key"]!=q["input"]["geometry"]["station"] or
                photo["camera_begin"]<=last["return_monotonic_seconds"]):
            raise ValueError("No newly issued post-authorization image")
    before=[x["key"] for x in published if x["event"]=="move_end" and x["t"]<reference["t"]]
    if before!=["S%d"%i for i in range(1,7)]:
        raise ValueError("A different flight prefix")
    groups={}
    for name,first,second in (("proposal",proposal,other),("reverse",other,proposal)):
        # The timer rig exposes the two ID destinations only when the
        # original residual service clock expires. No adaptive access.
        groups[name]=dict(world=data["world"],settings=data["settings"],prior=proposal,remaining=remaining,
             returned=[first,second],read_clocks=[dates[first],dates[second]])
    cells=[k+"-"+v for k,v in product(groups,STOPS)]
    Random(cfg["seed"]).shuffle(cells)
    return dict(source={str(p):digest(p) for p in (Path(__file__),reg,ep/"digests.json",
                    Path("scripts/flexed_v8_choice_points.py"),Path("scripts/flexed_v8_rejoin_motion.py"),
                    Path("scripts/flexed_v8_row.py"),Path("scripts/flexed_v8_cpu.py"),
                    Path("research/flexed_v8/arrival.py"),Path("research/flexible_scheduling/observed_return.py"),
                    Path("research/flexed_v8/mobile_referee.py"),Path("experiments/task_attack_integrity/run.py"))},
             order=cells,groups=groups,charges=cfg["policy"]["compute_ms"]/1000.,sends=0,
             scope="All six positions, one fresh unscored physical continuation each. "
                   "Same prior S6 service residue and per-ID clocks regardless of execution order. "
                   "H follows both service completions. The new photos are not judged by a model. "
                   "No data from this rig in development 17 scheduling.")


def analyze(r,rows):
    comparisons={}
    for stop in STOPS:
        a,b=(rows[arm+"-"+stop] for arm in ("proposal","reverse"))
        comparisons[stop]=dict(gain=a["suffix"]-b["suffix"],flight_saved=a["after_spare"]-b["after_spare"],
             gain_to_first=a["first"]-b["first"],return_gain=a["home"]-b["home"],
             intermediate=(a["suffix"]-b["suffix"])-(a["home"]-b["home"])-(a["first"]-b["first"]))
    return dict(registration=digest(ROOT/"registration.json"),rows=rows,comparisons=comparisons,sends=0,
                scope=r["scope"])


def measurement(ep,r,key):
    x=verify(ep,r["groups"][key.split("-")[0]],key)
    m=read(ep/"measurement.json")
    movements=lines(ep/"private/robot/flight.jsonl")
    # Separate arrival to H from genuine post-termination evidence.
    last=m["end"]-m["home_start"]
    return dict(x,home=last,stops=[v["key"] for v in movements if v["event"]=="native_stop"],
          confirmed_stops=[v["key"] for v in movements if v["event"]=="measured_hover"],
          after_spare=sum(b["t"]-a["t"] for a,b in zip(
              [v for v in movements if v["event"]=="move_start" and v["t"]>=m["start"]],
              [v for v in movements if v["event"]=="move_end" and v["t"]>=m["start"]])))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","next","verify"))
    args=p.parse_args()
    r=design()
    file=ROOT/"registration.json"
    if args.mode=="register":
        ROOT.mkdir(exist_ok=False)
        write(file,r)
        print(r["order"],digest(file))
        return
    if read(file)!=r:
        raise ValueError("Different study design")
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        results={}
        for key in r["order"]:
            ep=ROOT/key
            if not ep.exists():
                if args.mode!="next":
                    raise ValueError("Unstarted cell")
                from scripts.flexed_v8_cpu import check
                check()
                one(ep,key,r)
                result=measurement(ep,r,key)
                write(ep/"verified.json",result)
                print(key,result["suffix"],result["home"],result["path"],flush=True)
                return
            if not (ep/"verified.json").exists():
                raise ValueError("Retain failed measurement and inspect before any further action")
            results[key]=read(ep/"verified.json")
            if args.mode=="verify" and results[key]!=measurement(ep,r,key):
                raise ValueError("Changed physical evidence")
        if args.mode!="verify":
            raise ValueError("No unstarted cells")
        table=analyze(r,results)
        out=ROOT/"summary.json"
        if not out.exists():
            write(out,table)
        elif read(out)!=table:
            raise ValueError("Different result")
        print(table["comparisons"])


if __name__=="__main__":
    main()
