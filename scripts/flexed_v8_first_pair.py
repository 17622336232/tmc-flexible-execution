"""What happens to the whole mission if we change the first paid decision?

Only the simulation driver receives the hidden suffix. The intervention
reads the live action menu. A second launch always requires a second quote.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8 import material_execution as work,conditional_choice as cc
from scripts.flexed_v8_factors import FIRST
from scripts.flexed_v8_integrated_trials import Camera,trial,lines,digest,PHASES
from scripts.flexed_v8_second_commit import install,STUDY

TERMS="a15c2f7ed29b4428fa7f62fa90a9764f26e4aaf65734a57ee1dec4bad6feb754"
GRID=Path("outputs/flexed-v8/integrated-01/grid01.jsonl")
PILOT=Path("outputs/flexed-v8/joint-load-01/apply01.jsonl")
ORIGINAL=work.select
OPTIONS=("W","P","P+G","G","G-defer","G-defer-return")


def key(d):
    return tuple(d[k] for k in ("task","mask","fixture","phase"))


@lru_cache(None)
def frozen():
    if (digest(Path("docs/FLEXED_V8_FIRST_PAIR_PROTOCOL.md"))!=TERMS
            or digest(GRID)!=FIRST or digest(PILOT)!=STUDY):
        raise ValueError("Different source or precommitment")
    book={key(d):d for d in lines(GRID) if d["arm"]=="flexed"}
    if len(book)!=490:
        raise ValueError("Missing reference")
    old={key(d):d for d in lines(PILOT) if d.get("diagnostic",{}).get("case")=="recorded"}
    if len(old)!=3:
        raise ValueError("Missing prior interventions")
    first={}
    for (n,m,f,t),v in book.items():
        marks=[a for a in v["decisions_live"] if a["step"]==2 and a["stage"]=="pending"]
        if t=="no-window":
            if marks:
                raise ValueError("Action when no time is available")
            continue
        if not marks or "P+G" not in marks[0]["options"]:
            continue
        q=marks[0]
        pair=(q["selected"],tuple(["W"]+list(q["options"])),q["at"])
        if (q["seen"] or len(q["group"])!=1 or q["group"]!=[q["at"]] or
                pair!=first.setdefault(n,pair) or len(marks)!=1 or not q["proven"]):
            raise ValueError("Inconsistent opening observations")
    if set(first)!={82,83,84,85}:
        raise ValueError("Changed eligible tasks")
    return book,old,first


def planned():
    book,old,first=frozen()
    for cell in book:
        n,m,f,t=cell
        if n not in first:
            continue
        chosen,opts,at=first[n]
        if set(opts)!=(set(OPTIONS[:4]) if n==84 else set(OPTIONS)):
            raise ValueError("Unregistered paid choice")
        for name in opts:
            src="auto" if chosen==name or t=="no-window" else (
                 "pilot" if name=="P+G" and cell in old else "new")
            yield cell,name,src


def override(mode,quotes):
    def decide(p,f,l,w,s,c,o,age,allowed,*,stored=(),until=None,remote=None):
        q=ORIGINAL(p,f,l,w,s,c,o,age,allowed,stored=stored,until=until,remote=remote)
        if f or remote is not None:
            return q
        if (l or p.batch or p.next(f,l)!=p.order[:1] or bool(quotes)!=bool(stored)
                or len(quotes)>=2 or stored and tuple(stored)!=("D"+p.order[0][1:],)):
            raise ValueError("Intervention escaped the first pending question")
        group=p.next(f,l)
        routes=[p.route(f,r,l) for r in p.active_bits(f)]
        pool=cc.candidates(p,group,f,routes,allowed,w.at,l,stored,o)
        options={k.label:k for k in pool}
        options["W"]=cc.Prefix("W",(),l)
        name=mode if not stored else "G" if mode=="P+G" else "W"
        if len(options)!=len(pool)+1 or name not in options:
            raise ValueError("No unique choice in the actual menu")
        action=options[name]
        proof=q["checks"].get(name,{})
        quotes.append(dict(at=w.at,action=name,proven=bool(proof.get("ok")),chosen=q["selected"],
                   left=w.seconds,price=proof.get("seconds"),age=age,why=q.get("why"),
                   offers=q["alternatives"],options={k:v.get("gain_s") for k,v in q["scores"].items()}))
        if not q["checks"]["W"].get("ok") or not proof.get("ok") or perf_counter()>=until:
            return dict(q,selected="W",pivot=None,why="no-live-proof",target=None)
        return dict(q,selected=name,pivot=None,why="registered-first-probe",
            delayed=action.later,visits=action.visits,proof=proof,return_order=action.follow,
            target=action.visits[0] if action.visits else None)
    return decide


def read_channel(data,photos):
    qs=data.get("question_photos",())
    if not qs:
        return []
    if len(photos)!=len(qs):
        raise ValueError("Lost attachment")
    return [dict(site=q["view"],field=q["field"],picture=q["image_id"],
          current=q["image_id"]==data.get("current_image_id"),
          station=data.get("geometry",{}).get("station"),compact="instrument" in data,
          historical=p["label"].startswith("HISTORICAL ")) for q,p in zip(qs,photos)]


def evaluate(cell,mode):
    marks=[]
    journal=[]
    channels=[]
    def setup(stack,robot):
        install(stack,robot,"recorded",{})
        logger=robot.log
        request=Camera.request
        def watch(kind,**q):
            if kind in ("material-released","advance","advance-photo","advance-withdrawn","receipt",
                        "retained-material","selection") and (kind!="selection" or q.get("step")==2):
                record={k:q[k] for k in ("step","site","selected","exposure","photo","current",
                        "accepted","captured","stage","why","local_write","received") if k in q}
                journal.append(dict(record,event=kind,time=robot.flight.now))
            return logger(kind,**q)
        def audit(cam,prompt,data,images):
            notes=read_channel(data,images)
            value=request(cam,prompt,data,images)
            channels.extend(dict(note,start=cam.starts[cam.calls],stop=cam.ends[cam.calls]) for note in notes)
            return value
        stack.enter_context(patch.object(robot,"log",watch))
        stack.enter_context(patch.object(Camera,"request",audit))
        stack.enter_context(patch.object(work,"select",override(mode,marks)))
    v=trial(cell+("flexed",),None,observe=setup)
    return dict(v,probe=mode,quotes=marks,channel=channels,launches=journal)


def agenda():
    return [(k,m) for k,m,s in planned() if s=="new"]


def run(path,resume):
    path.parent.mkdir(exist_ok=True,parents=True)
    queue=agenda()
    start=lines(path) if resume else []
    if [(key(d),d["probe"]) for d in start]!=queue[:len(start)]:
        raise ValueError("Different resume point")
    with path.open("a" if resume else "x") as out:
        for i,(cell,m) in enumerate(queue[len(start):],len(start)):
            v=evaluate(cell,m)
            print(json.dumps(v,allow_nan=False),file=out,flush=True)
            if (i+1)%100==0:
                print(i+1,flush=True)
    data=lines(path)
    print(digest(path),len(data),Counter(x.get("reason") for x in data if not x["complete"]))


SEAL="02a1c31f6dab60508293c7b1a28e2984838d835d2111100e285a0f367611aa8d"


def reference_channels():
    from scripts.flexed_v8_stage_bank import input_scope,root
    from scripts.flexed_v8_forward_history import FULL
    totals=Counter()
    for n in FULL:
        for arm in ("original","srdrone","typefly","flexed"):
            for v in lines(root(n)/arm/"private/robot/model_calls.jsonl"):
                data=v["input"]
                qs=data.get("question_photos",())
                if len(qs)!=1:
                    continue
                q=qs[0]
                station=data.get("geometry",{}).get("station")
                state=("current" if q["image_id"]==data.get("current_image_id") else
                       "unknown-station" if not station else "retained" if q["view"]!=station
                       else "same-position")
                totals[q["view"][0],q["field"],input_scope(data),state,bool(v.get("error"))]+=1
    for (kind,field,role,state,error),count in sorted(totals.items()):
        yield dict(kind=kind,field=field,role=role,state=state,error=error,count=count)


def check(v,method,source,first):
    n,m,f,t=key(v)
    auto,opts,at=first[n]
    if (not v["complete"] or not v["reviewed"] or v["actual_requests"] or v["missing"]
            or v["clipped"] or v["width"]!=1 or v["legs"][0]!=at or v["legs"][-1]!="H"
            or v["asked"]!=v["observed"] or v["peak_ms"]>40 or v["elapsed"]>720.
            or v["thin"] and (v["legs"]!=["S2","D2","S1","H"] or n!=84 or t!="long"
                 or v["observed"]!=[["S2"],["D2"]] or method!="P+G")):
        raise ValueError("Different or incomplete terminal")
    here="D"+at[1:]
    hit=m[int(at[1:])-1]=="1"
    active=t!="no-window"
    if source=="new":
        signals=v["quotes"]
        issued=[a for a in v["launches"] if a.get("step")==2 and a["event"]=="advance"]
        labels=[a["selected"] for a in issued]
        if (v["probe"]!=method or not signals or any(not a["proven"] for a in signals)
             or signals[0]["action"]!=method or ["W"]+signals[0]["offers"]!=list(opts)
             or v["channel"][0]["site"]!=at or not v["channel"][0]["current"]
             or [q["site"] for q in v["channel"]]!=[g[0] for g in v["asked"]]
             or any(len(g)!=1 for g in v["asked"])
             or labels!=([method] if method!="W" else [])+["G"]*(len(signals)==2 and method=="P+G")
             or any(not a["local_write"]<=a["time"]<v["channel"][0]["stop"] for a in issued)):
            raise ValueError("Different pre-reply actuation")
        if signals[0]["chosen"]!=auto and v["tested"].get(auto,{}).get("excluded")!="quote-window-ended":
            raise ValueError("Different automatic quote without a computation stop")
    if method!="P+G" or not active:
        return {}
    pilot=source=="pilot"
    second=len(v["quotes"])>1
    if pilot:
        stops=[x["site"] for x in v["actual"] if x["kind"]=="advance"]
        if (not second or stops!=[here,"S2"] or not all(x["proven"] for x in v["quotes"])
                or v["used"]!=int(hit) or v["timely"]!=int(hit)
                or hit and v["asked"][:2]!=[[at],[here]]):
            raise ValueError("Different previous control")
    else:
        shots=[a for a in v["launches"] if a.get("step")==2 and a["event"]=="advance-photo" and a["site"]==here]
        done=v["channel"][0]["stop"]
        if second!=bool(shots and shots[0]["received"]<done):
            raise ValueError("Missed shutter boundary")
        copies=[u for u in v["launches"] if u["event"]=="material-released" and u["site"]==here]
        restored=[u for u in v["channel"] if u["site"]==here]
        if len(restored)!=int(hit) or len(copies)!=int(second and hit):
            raise ValueError("Conditional read occurred at the wrong time")
        if copies:
            token,c=copies[0],restored[0]
            accepted=next(e for e in v["launches"] if e.get("accepted")==[at])
            if (token["exposure"]!=shots[0]["exposure"] or token["photo"]!=c["picture"]
                    or token["current"]==here or c["current"] or not c["historical"]
                    or c["compact"]!=(n==83) or c["station"]!=(None if c["compact"] else token["current"])
                    or not done<=accepted["time"]<=token["time"]<=c["start"] or not v["timely"]):
                raise ValueError("Unverified material uptake")
    return dict(next_move=int(second),retained=int(second and hit),
                missing_clock=int(second and hit and n!=83))


def limits(options,entries,weight,auto):
    """Population lower envelopes. Diagnostics only, never fed to a policy."""
    mass=sum(weight(x) for x in entries)
    def value(rows,mode):
        return sum(row[mode]["elapsed"]*weight(row) for row in rows)/mass
    same=value(entries,auto)
    free=min(value(entries,j) for j in options)
    phases={v[auto]["phase"] for v in entries}
    by_time=sum(min(value([v for v in entries if v[auto]["phase"]==t],j) for j in options)
                for t in sorted(phases))
    by_outcome=sum(min(value([v],j) for j in options) for v in entries)
    if not by_outcome<=by_time+1.e-8 or not by_time<=free+1.e-8 or not free<=same+1.e-8:
        raise ValueError("Invalid oracle ordering")
    return dict(auto_s=same,one_choice_s=free,known_clock_s=by_time,known_all_s=by_outcome,
            one_gain=same-free,clock_gain=same-by_time,oracle_gain=same-by_outcome)


def threshold(x,y):
    """Positive probability region for (1-p)*x+p*y < 0, not a fitted trigger."""
    if x>=0 and y>=0:
        return "never",None
    if x<0 and y<0:
        return "always",None
    return ("above" if x>y else "below"),x/(x-y)


def report(path,prefix):
    from statistics import mean as across
    from scripts.flexed_v8_context_measure import save
    from scripts.flexed_v8_design_support import design
    if digest(path)!=SEAL:
        raise ValueError("Different experiment")
    data=lines(path)
    if [(key(v),v["probe"]) for v in data]!=agenda():
        raise ValueError("Different denominator")
    book,old,first=frozen()
    probe={(key(r),r["probe"]):r for r in data}
    rows={}
    for cell,mode,src in planned():
        v=probe[cell,mode] if src=="new" else (old if src=="pilot" else book)[cell]
        extra=check(v,mode,src,first)
        rows.setdefault(cell,{})[mode]=dict(v,**extra)
    results=[]
    ceilings=[]
    cuts=[]
    paired=[]
    design_weights=design()
    for n,(auto,options,at) in first.items():
        by_mask=Counter(design_weights[n])
        items=[v for j,v in rows.items() if j[0]==n]
        if any(set(x)!=set(options) for x in items):
            raise ValueError("Missing alternative")
        for k,v in rows.items():
            if k[0]!=n or k[-1]=="no-window":
                continue
            pg=v["P+G"]
            paired.append(dict(task=n,mask=k[1],fixture=k[2],phase=k[3],actual=auto,
                 first=int(k[1][int(at[1:])-1]),auto_s=v[auto]["elapsed"],p_s=v["P"]["elapsed"],
                 pg_s=pg["elapsed"],onward=pg["next_move"],remote=pg["retained"],
                 unmatched=pg["missing_clock"],thin=pg["thin"],pg_wait_s=pg["wait"],
                 auto_wait_s=v[auto]["wait"],pg_flight_s=pg["travel"],auto_flight_s=v[auto]["travel"],
                 pg_issued=pg["calls"],pg_adopted_total=pg["used"]))
        for scale in ("design","uniform"):
            def wt(y):
                return by_mask[y[auto]["mask"]] if scale=="design" else 1
            ceilings.append(dict(task=n,weight=scale,cells=len(items),auto=auto,**limits(options,items,wt,auto)))
            for clock in ("all",*PHASES):
                group=[v for v in items if clock=="all" or v[auto]["phase"]==clock]
                def mean(fn,subset=None):
                    block=group if subset is None else subset
                    total=sum(wt(x) for x in block)
                    if total:
                        return sum(fn(x)*wt(x) for x in block)/total
                for method in options:
                    def avg(col,sub=None):
                        return mean(lambda v:v[method].get(col,0),sub)
                    def diff(v):
                        return v[method]["elapsed"]-v[auto]["elapsed"]
                    gain=-mean(diff)
                    results.append(dict(task=n,weight=scale,phase=clock,option=method,
                        cells=len(group),complete=sum(v[method]["complete"] for v in group),
                        elapsed=avg("elapsed"),gain=gain,wait=avg("wait"),motion=avg("travel"),
                        shutters=avg("shots"),calls=avg("calls"),cpu_ms=avg("cpu_ms"),
                        uptake=avg("used"),onward=avg("next_move"),retained=avg("retained"),
                        unmatched=avg("missing_clock"),thin=sum(v[method]["thin"] for v in group),
                        benefit=sum(diff(v)<-.25 for v in group)))
                    if method not in ("P","P+G") or clock=="no-window" or scale!="design":
                        continue
                    def hit(v):
                        return int(v[auto]["mask"][int(at[1:])-1])
                    lo,hi=[mean(diff,[v for v in group if hit(v)==i]) for i in (0,1)]
                    rule,switch=threshold(lo,hi) if hi is not None else ("unsupported",None)
                    exposure=avg("missing_clock")
                    cuts.append(dict(task=n,phase=clock,mode=method,hit_rate=mean(hit),miss_debit=lo,
                            hit_debit=hi,favorable=rule,threshold=switch,gain=gain,
                            unmatched=exposure,unhidden_break_even_s=gain/exposure if exposure and gain>0 else None))
    overall=[]
    for scale in ("design","uniform"):
        for omit in (0,*first):
            free=[v for v in ceilings if v["weight"]==scale and v["task"]!=omit]
            values={k:across(v[k] for v in free) for k in ("auto_s","one_gain","clock_gain","oracle_gain")}
            for method in ("W","P","P+G","G"):
                entries=[r for r in results if r["phase"]=="all" and r["weight"]==scale
                         and r["task"]!=omit and r["option"]==method]
                if len(entries)!=len(free):
                    raise ValueError("Incomplete task family")
                values[{"W":"wait","P":"hold","P+G":"carry","G":"forward"}[method]+"_gain"]=across(r["gain"] for r in entries)
            overall.append(dict(weight=scale,omit=omit,**values))
    save(prefix,"FLEET",overall)
    channels=list(reference_channels())
    if (sum(v["count"] for v in channels)!=617 or
            sum(v["count"] for v in channels if v["kind"]=="D")!=205):
        raise ValueError("Changed service history")
    for name,payload in (("COST",results),("LIMIT",ceilings),("INPUT",channels),("PHASE",cuts),("PAIRS",paired)):
        save(prefix,name,payload)
    print("windows",len(rows),"interventions",len(probe),"remote",sum(v["remote"] for v in paired),
          "unmatched",sum(v["unmatched"] for v in paired),"all",len(paired))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--read",type=Path)
    args=parser.parse_args()
    if args.read:
        report(args.path,args.read)
    else:
        run(args.path,args.resume)
