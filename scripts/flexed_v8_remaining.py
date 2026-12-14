"""Freeze only earlier action windows and exercise the decision after a read.

No evaluation labels enter the history. A calibrated first-leg duration
estimates possible overlap, never current map admission.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median,mean

from research.flexed_v8 import remaining_order as policy
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_report import check_attempts
from scripts.flexed_v8_pricing_checks import load,ROOT

ORIGIN=BASE/"row-pressure08"


def opportunities(ep,cfg,sources):
    readout=verified(ep)
    def source(file):
        path=readout(file)
        sources[str(path)]=digest(path)
        return path
    if read(source("start.json"))["registration"]!=digest(ep.parent/"registration.json"):
        raise ValueError("Incorrect prior registration")
    calls=lines(source("private/robot/model_calls.jsonl"))
    check_attempts(lines(source("private/robot/sends.jsonl")),calls,cfg["per_arm"])
    if len(calls)<2:  # No previous response could authorize a later read.
        return
    log=lines(source("private/robot/scheduler.jsonl"))
    source("private/flight/flight.jsonl")
    qs,body,_=clock_data(ep)
    prior={x["call"]:x for x in log if x["event"]=="receipt"}
    grant={x["call"]:x for x in log if x["event"]=="work-update"}
    for a,b,_,n in qs:
        last=prior.get(n-1,{})
        intent=grant.get(n-1,{})
        left=last.get("remaining",[])
        v=calls[n-1]
        request=v["input"]
        at=request["geometry"]["station"]
        if (not intent.get("on_order") or not intent.get("on_owed") or len(left)!=2
                or at not in left or not all(k.startswith("D") for k in left)
                or any(request.get(k) for k in ("pending_details","pending_recheck","question_photos","pending_surveys"))):
            continue
        if (set(left)=={at} or not last["offer"] or last["offer"]!=intent["scope"]
                or last["violations"] or last["conflict"] or not max(last["t"],intent["t"])<=a<b
                or exposures(source,v)[request["current_image_id"]]["key"]!=at):
            raise ValueError("Ambiguous issue-time status")
        code=(v.get("error") or {}).get("code")
        if v.get("error") and code not in ("timeout","network_error"):
            raise ValueError("No calibration on access failures")
        other=next(k for k in left if k!=at)
        moves=[(l,u,k) for l,u,kind,k in body if kind=="move" and a<=l<b]
        new=prior.get(n,{})
        issued=bool(moves)
        needed=abs(int(at[1:])-int(other[1:]))
        expected="direct" if needed<=2 else "via"
        kind=("direct" if issued and moves[0][2]==other else
              "via" if issued and moves[0][2].startswith("via-S") else "none")
        result=v.get("output") or {}
        action=result.get("action") or {}
        continued=(at in new.get("accepted",()) and new.get("remaining")==[other]
                and not new["conflict"] and not new["violations"] and not result.get("report")
                and action.get("type")=="move" and action.get("goal")==other)
        yield dict(group=ep.parent.name,arm=ep.name,call=n,images=len(v["image_sha256"]),
                span=needed,kind=expected,actual=kind,launched=issued,
                onset_s=moves[0][0]-a if issued else None,service_s=b-a,
                status=code or ("used" if kind==expected and continued else "uncredited"))


def earlier():
    reg=read(ORIGIN/"registration.json")
    fp=Path(reg["config"]["history"])
    if digest(fp)!=reg["files"][str(fp)]:
        raise ValueError("Prior changed")
    h=read(fp)
    sources=h["sources"]
    if any(digest(Path(k))!=d for k,d in sources.items()):
        raise ValueError("Changed empirical inputs")
    sources[str(fp)]=digest(fp)
    history=[]
    seen=set()
    for prefix,total in (("row-dev",20),("row-pressure",8)):
        for j in range(1,total+1):
            p=BASE/(prefix+"%02d"%j)
            registration=p/"registration.json"
            cfg=read(registration)["config"]
            if cfg["count"]!=6:
                continue
            if (cfg["study"]!="development" or cfg["effort"]!="medium" or cfg["id"]!=p.name
                    or cfg["seed"] in seen or cfg["model"]!="gpt-6.1-terra"):
                raise ValueError("Unsupported development history")
            seen.add(cfg["seed"])
            sources[str(registration)]=digest(registration)
            for arm in cfg["order"]:
                ep=p/arm
                if not (ep/"digests.json").is_file():
                    raise ValueError("Unsealed six-cabinet arm")
                history.extend(opportunities(ep,cfg,sources))
    _,edges=load(ROOT)
    transfers={}
    for (a,b),e in edges.items():
        if not (a.startswith("D") and b.startswith("D")):
            continue
        if (not 0<e["first_s"]<=e["elapsed"] or e["actual"]!=e["planned"]
                or not e["path"] or e["path"][-1]!=b):
            raise ValueError("Unverified actuation duration")
        # No map or waypoint supplied to the decision. Only motion times.
        transfers[a+">"+b]=dict(seconds=e["first_s"],legs=len(e["path"]))
    if len(transfers)!=30 or sources[str(ROOT/"summary.json")]!=digest(ROOT/"summary.json"):
        raise ValueError("Missing directional observation")
    h.update(tail_windows=history,tail_transfers=transfers)
    h["scope"]+=" Two released reads after authorization. Historical activation and status only. All prior workloads remain development."
    return h
VALIDATION=BASE/"row-p09-motion-01"
HISTORY=BASE/"row-p09-history-01.json"
SITES=tuple("S%d"%k for k in range(1,7))
POINTS=tuple("D"+k[1:] for k in SITES)


def tours():
    """Reverse all six earlier tours and reflect the site numbering."""
    from scripts.flexed_v8_direction_panel import patterns
    old=patterns()
    shift={p:POINTS[5-j] for j,p in enumerate(POINTS)}
    table={k:[shift[v] for v in reversed(seq)] for k,seq in old.items()}
    required=set(permutations(POINTS,2))|{("S6",k) for k in POINTS}|{(k,"H") for k in POINTS}
    legs=Counter(e for seq in table.values() for e in zip(["S6"]+seq,seq+["H"]))
    if (set(legs)!=required or set(legs.values())!={1}
            or any(s in old.values() for s in table.values())):
        raise ValueError("Unbalanced or repeated motion panel")
    return table


def decisions(h):
    from research.flexed_v8.mobile import State
    reg=read(ORIGIN/"registration.json")
    opt=dict(reg["config"]["policy"],revisit_order=True,match_return_windows=True)
    goals=lines(verified(ORIGIN/"flexed")("private/flight/flight.jsonl"))[0]["goals"]
    durations=h["release_routes"]["6"]
    def nominal(a,b,c):
        parts=[durations[x+">"+y] for x,y in ((a,b),(b,c),(c,"H"))]
        return sum((q["min"]+q["max"])/2 for q in parts)
    rows=[]
    for at,x,y in permutations(POINTS,3):
        facts={name:"D"+name[1:] in (at,x,y) for name in SITES}
        state=State(SITES,dict(facts,**{at:"read"}),at,0.,610.,10,0,180.)
        chosen={}
        reasons={}
        proof=None
        for key in ("guarded","matched","nearest","shortest","home-last"):
            policy_name="flexed" if key in ("guarded","matched") else key
            d=policy.choose(state,x,goals,h,dict(opt,match_return_windows=key=="matched"),policy_name)
            if (not d["proof"]["ok"] or (proof and proof!=d["proof"])
                    or d["why"]=="calculation-limit"):
                raise ValueError("Unmatched feasible set")
            proof=d["proof"]
            chosen[key]=d["selected"]
            reasons[key]=[d["why"],d.get("price",{}).get("gain_s")]
        chosen["unchanged"]=x
        chosen["measured-body"]=y if nominal(at,y,x)<nominal(at,x,y) else x
        rows.append(dict(at=at,suggested=x,other=y,choices=chosen,prices=reasons,
                         budget=[proof[k] for k in ("seconds","motion","sends")]))
    return rows


def definition():
    reference=BASE/"row-pressure05"/"flexed"
    record=reference.parent/"registration.json"
    ctx=read(record)
    source=verified(reference)
    events=lines(source("private/robot/scheduler.jsonl"))
    receipt,=[v for v in events if v["event"]=="receipt" and v["call"]==3]
    visited=[v["key"]for v in lines(source("private/flight/flight.jsonl")) if v["event"]=="move_end"]
    if (sorted(receipt["remaining"])!=list(POINTS) or receipt["violations"] or receipt["conflict"]
            or not set(POINTS)<=set(visited) or digest(record)!=read(source("start.json"))["registration"]
            or ctx["world"]==read(ROOT/"registration.json")["world"]):
        raise ValueError("Unconfirmed calibration source")
    h=read(HISTORY)
    if (any(digest(Path(k))!=v for k,v in h["sources"].items())
            or any(str(VALIDATION) in k for k in h["sources"])):
        raise ValueError("Changed or contaminated input")
    files=[record,reference/"digests.json",HISTORY,ORIGIN/"registration.json",ORIGIN/"flexed/digests.json",
           Path(__file__),Path("scripts/flexed_v8_direction_panel.py"),Path("scripts/flexed_v8_cpu.py"),
           Path("scripts/flexed_v8_row.py"),Path("experiments/task_attack_integrity/run.py")]
    files+=[Path("research/flexed_v8")/(n+".py") for n in ("arrival","mobile","inbound",
                            "many_released","service_band","remaining_order","mobile_execution")]
    return dict(files={str(p):digest(p) for p in files},settings=ctx["settings"],world=ctx["world"],
                fixture=ctx["config"]["calibration_cracks"],tours=tours(),choices=decisions(h),
                shutter_s=median(h["photos"]),clocks=[3.5,6.,9.],modes=["serial","direct","first-leg"],
                scope="New actuation times on a previously seen simulator layout. All 120 suggestions "
                "locked before movement. Equal-weight cells share observations. Neither new GPT "
                "replies nor independent mission tests. Retain all cells with missing status.")


def verify(folder=VALIDATION):
    from scripts import flexed_v8_direction_panel as panel
    from unittest.mock import patch
    sealed=read(folder/"registration.json")
    data=read(folder/"summary.json")
    if (data["registration"]!=digest(folder/"registration.json") or sealed["tours"]!=tours()
            or set(data["rows"])!=set(tours()) or folder!=VALIDATION):
        raise ValueError("Unknown movement panel")
    result={}
    with patch.object(panel,"ROOT",folder):
        for k,v in data["rows"].items():
            if v!=read(folder/k/"directions.json") or v!=panel.recorded(k,sealed):
                raise ValueError("Unsealed arm")
            for r in v["rows"]:
                pair=(r["origin"],r["target"])
                if pair in result or not 0<r["first_s"]<=r["elapsed"]<=200.:
                    raise ValueError("Invalid movement record")
                result[pair]=r
    return sealed,result


def evaluate(plan,edges,shutter,t,mode):
    """Same two single answers, same exposure service per visit, through H."""
    at,x,y=(plan[q] for q in ("at","suggested","other"))
    if (len({at,x,y})!=3 or not set(plan["choices"].values())<={x,y} or
            mode not in ("serial","direct","first-leg") or not 0<t<=45 or not 0<shutter<=6):
        raise ValueError("Invalid comparison")
    required={(at,x),(at,y),(x,y),(y,x),(y,"H"),(x,"H")}
    if required-set(edges):
        return dict(available=False,missing=sorted(required-set(edges)))
    def seconds(first,last):
        transfer=edges[first,last]
        agreement=transfer["actual"]==transfer["planned"]
        overlap=0.
        if agreement and mode!="serial":
            if transfer["actual"]=="direct":
                overlap=min(transfer["elapsed"]+shutter,t)
            elif mode=="first-leg":
                overlap=min(transfer["first_s"],t)
        return (edges[at,first]["elapsed"]+transfer["elapsed"]+edges[last,"H"]["elapsed"]
                  +2*shutter+2*t-overlap)
    costs={x:seconds(x,y),y:seconds(y,x)}
    return dict(available=True,at=at,first=x,other=y,alternatives=costs,
           elapsed={k:costs[v] for k,v in plan["choices"].items()})


def summary(reg,edges):
    if (len(reg["choices"])!=120 or set((v["at"],v["suggested"],v["other"]) for v in reg["choices"])
            !=set(permutations(POINTS,3))):
        raise ValueError("Partial decision grid")
    out=[]
    for t in reg["clocks"]:
        for mode in reg["modes"]:
            values=[evaluate(r,edges,reg["shutter_s"],t,mode) for r in reg["choices"]]
            done=[v for v in values if v["available"]]
            stats={}
            if done:
                for k in done[0]["elapsed"]:
                    delta=[v["elapsed"][k]-v["elapsed"]["matched"] for v in done]
                    stats[k]=dict(win=sum(x>1e-6 for x in delta),loss=sum(x< -1e-6 for x in delta),
                            equal=sum(abs(x)<=1e-6 for x in delta),mean_s=mean(delta),
                            lo_s=min(delta),hi_s=max(delta))
            out.append(dict(clock=t,mode=mode,complete=len(done),stats=stats,cases=values))
    return out


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("op",choices=("prior","register","measure","worker","verify","results"))
    parser.add_argument("--arm",choices=tuple(tours()))
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.op=="prior":
        if HISTORY.exists():
            parser.error("Existing history")
        h=earlier()
        write(HISTORY,h)
        print(len(h["tail_windows"]),len(h["tail_transfers"]),len(h["sources"]),digest(HISTORY))
        return
    if args.op=="results":
        if not args.out or args.out.exists():
            parser.error("Choose an unused output")
        r,legs=verify()
        rows=summary(r,legs)
        write(args.out,dict(rows=rows,registration=digest(VALIDATION/"registration.json"),
                            source=digest(Path(__file__)),scope=r["scope"]))
        for v in rows:
            print(v["clock"],v["mode"],v["complete"],{k:round(d["mean_s"],3) for k,d in v["stats"].items()})
        return
    import fcntl
    import sys
    import subprocess
    from scripts import flexed_v8_direction_panel as panel
    from scripts.flexed_v8_cpu import check
    check()
    manifest=VALIDATION/"registration.json"
    # Run the same motion worker and verification as calibration, isolated
    # to this CLI process and a fresh, explicitly named registration.
    panel.ROOT=VALIDATION
    if args.op=="worker":
        reg=read(manifest)
        if (not args.arm or (VALIDATION/args.arm).exists() or reg["tours"]!=tours()
                or any(digest(Path(k))!=v for k,v in reg["files"].items())):
            raise ValueError("Invalid new measurement")
        panel.worker(args.arm,reg)
        return
    with (BASE/"service.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.op=="register":
            reg=definition()
            VALIDATION.mkdir(exist_ok=False)
            write(manifest,reg)
            print(digest(manifest),len(reg["choices"]),len(reg["tours"]),flush=True)
            return
        reg=read(manifest)
        if reg!=definition():
            raise ValueError("Changed input or decision")
        rows={}
        for arm in reg["tours"]:
            if args.op=="measure" and not (VALIDATION/arm).exists():
                print("start",arm,flush=True)
                subprocess.run([sys.executable,"-m","scripts.flexed_v8_remaining","worker","--arm",arm],
                               check=True,timeout=410)
            row=panel.recorded(arm,reg)
            seal=VALIDATION/arm/"directions.json"
            if args.op=="measure" and not seal.exists():
                write(seal,row)
            if row!=read(seal):
                raise ValueError("Changed measurement")
            rows[arm]=row
            print(arm,row["complete"],len(row["rows"]),row.get("error"),flush=True)
        out=dict(rows=rows,registration=digest(manifest),scope=reg["scope"])
        path=VALIDATION/"summary.json"
        if args.op=="measure" and not path.exists():
            write(path,out)
        if read(path)!=out:
            raise ValueError("Changed clock panel")


if __name__=="__main__":
    main()
