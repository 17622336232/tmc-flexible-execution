"""Receipt-to-report mechanism check. Never a new natural flight.

The first four-image decision and first early departure are autonomous
in the warehouse. Force one additional legal leg only in the intervention
arms. Keep the strong one-leg comparison intact, including intermediate
stops, replies, camera shape, timing profile and arrival rechecks.
"""
from argparse import ArgumentParser
from itertools import product
from scripts.flexed_v8_live_slots import controls
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import json

from research.flexed_v8 import second_visit as second
from scripts.flexed_v8_terminal_window import (cameras,source,Routes,mission,verified,shares,
                PHASES,ENABLE,augmented,snapshots,design,lines,save)
from scripts.flexed_v8_slot_transfer import panels,measured,Camera

METHODS=("one","automatic","first-legal","lose-photo")


def time_inputs():
    for k in PHASES:
        yield k,k,Camera
    for i,v in enumerate(panels()):
        if v["task"]==83 and v["mask"]:
            tape=dict(joint=dict(duration=[v["seconds"]],write_s=[v["write_s"]]))
            yield "transfer-"+str(i),"ordinary",measured(Camera,tape)


def proof_intervention(q):
    """Use the first *certified* alternative. The live gate still applies."""
    if q.get("why") in ("unmatched-stored-read","calculation-limit") or not q["checks"].get("W",{}).get("ok"):
        return q
    for site in q["alternatives"]:
        proof=q["checks"].get(site,{})
        if proof.get("ok"):
            return dict(q,selected="P-"+site,target=site,visits=(site,),proof=proof,why="controlled-second")
    return q


def trial(params,boundaries,m,phase,clock,arm,*,invalidate=False):
    src,flags=params
    cal=Routes(src[-1],src[0]["transfer"]["scene"],boundaries)
    f=dict(flags,check_pair_window=True,second_visit=arm!="one",
           row_material=True,staged_quotes=True,**ENABLE)
    raw_quote=second.quote
    original=second.handoff
    def choose(*args,**kwargs):
        return proof_intervention(raw_quote(*args,**kwargs))
    def handoff(work,at,task):
        if invalidate:
            # Alter only the fingerprint in the controller's private slot.
            # Never change the simulator photograph or the evidence journal.
            from dataclasses import replace
            item,frame=work.saved
            work.saved=replace(item,digest="-invalid-"),frame
        if arm=="lose-photo":
            work.discard("test-no-retention")
            return
        original(work,at,task)
        if arm=="same-order" and work.second_receipt:
            # Both proof branches were checked before the change in
            # custody. Keep the newly selected order on the fallback too.
            work.second_receipt=None
            work.discard("controlled-loss-after-verified-order")
    trace={}
    def prepare(stack,robot):
        robot.flight.platform.fixed_until_movement=True
        if arm in ("first-legal","lose-photo","same-order"):
            stack.enter_context(patch.object(second,"quote",choose))
            stack.enter_context(patch.object(second,"handoff",handoff))
    def inspect(body,cam,report,log,audit):
        decisions=[e for e in log if e.get("stage")=="after-shutter"]
        moves=[e for e in log if e["event"]=="advance" and e["step"]==2]
        consummated=[e for e in log if e["event"]=="consumed-material"]
        old=[e for e in log if e["event"]=="advance-photo" and e["step"]==2]
        if cal.open or len(moves)>2 or len(consummated)>1:
            raise ValueError("Open route or duplicated read")
        if len(moves)==2:
            if not decisions or not old or old[0]["received"]>moves[1]["t"]:
                raise ValueError("Unobserved departure")
            last=decisions[-1]
            proof=last["proof"]
            if not (proof["ok"] and proof["cached_paths"]>0 and proof["reacquire_s"]<=proof["seconds"]
                    and proof["retained_s"]<=proof["seconds"] and last["checks"]["W"]["ok"]
                    and last["target"]==moves[1]["site"] and moves[1]["origin"]==moves[0]["site"]):
                raise ValueError("No full recovery proof")
        if consummated:
            e=consummated[0]
            x=old[0]
            site=e["site"]
            if (site==e["at"] or e["exposure"]!=x["exposure"] or x["site"]!=site
                    or e["exposure"]!=cam.final_exposures[site] or e["step"] not in cam.sent
                    or cam.sent[e["step"]]["question_photos"][0]["image_id"]!=e["photo"]
                    or len(cam.sent[e["step"]]["question_photos"])!=1
                    or cam.starts[e["step"]]<cam.ends[2]):
                raise ValueError("Remote image not delivered or released")
        last=decisions[-1] if decisions else {}
        trace.update(reason2=last.get("why","no-window"),forecast=last.get("scores"),
                     quotes2=len(decisions),latest_support=last.get("blocks"),
                     remote=len(consummated),read_at=consummated[0]["at"] if consummated else "",
                     next_site=moves[1]["site"] if len(moves)==2 else "",
                     first_source=old[0]["site"] if old else "",
                     landing=next((v.get("landing","") for v in log if v.get("stage")=="resume-photo"),""),
                     extra_shutter=len(old)>1)
    v=mission(*src,m,phase,flags=f,calendar_class=clock,route_calendar=cal,
              setup_control=prepare,inspect=inspect)
    return dict(arm=arm,**trace,**v)


def setup():
    return source(83,next(iter(snapshots()))[1],augmented(),cameras()),list(shares(verified()))


def run():
    params,via=setup()
    for i,(label,phase,clock) in enumerate(time_inputs()):
        for j,m in enumerate(sorted(set(design()[83]))):
            for k in range(len(METHODS)):
                a=METHODS[(k+j+i)%len(METHODS)]
                yield dict(when=label,**trial(params,via,m,phase,clock,a))
        print("complete",label,flush=True)


def compare(rows):
    book={(v["when"],v["mask"],v["arm"]):v for v in rows}
    masks=set(design()[83])
    times=[x[0] for x in time_inputs()]
    if len(rows)!=len(book) or set(book)!={(t,m,a) for t in times for m in masks for a in METHODS}:
        raise ValueError("Missing frequencies or cases")
    for (t,m,a),v in book.items():
        if (v["width"]!=4 or not v["complete"] or v["fields"]!=4+m.count("1")
                or v["missing"] or v["thin"] or v["calls"]!=2+m.count("1")
                or v["legs"][-1]!="H" or v["clipped"] or v["action"]!=book[t,m,"one"]["action"]):
            raise ValueError(("Incompatible trajectory",t,m,a))
        if a=="lose-photo" and v["remote"] or v["remote"]>v["timely"]:
            raise ValueError("Timing or source error")
        if a=="first-legal":
            comparator=book[t,m,"lose-photo"]
            if v["next_site"]!=comparator["next_site"]:
                raise ValueError("The paired physical intervention changed")
            if v["remote"] and comparator["legs"].count(v["first_source"])!=2:
                raise ValueError("The comparison did not need this return")
    for t in times:
        for a in METHODS:
            if len({book[t,m,a]["next_site"] for m in masks})!=1:
                raise ValueError("The choice depends on a future outcome")
            values=[book[t,m,a] for m in sorted(masks)]
            for how in ("all","used","miss"):
                cells=[v for v in values if how=="all" or bool(book[t,v["mask"],"first-legal"]["remote"])==(how=="used")]
                if not cells:
                    continue
                def gain(other,key="elapsed"):
                    return mean(book[t,v["mask"],other][key]-v[key] for v in cells)
                yield dict(clock=t,arm=a,group=how,cases=len(cells),agent_advanced=sum(bool(v["next_site"]) for v in cells),
                         via_old_picture=sum(v["remote"] for v in cells),total_s=mean(v["elapsed"] for v in cells),
                         cpu_ms=mean(v["cpu_ms"] for v in cells),over_one=gain("one"),
                         over_loss=gain("lose-photo"),travel_over_loss=gain("lose-photo","travel"),
                         images_over_loss=gain("lose-photo","shots"),wait_over_one=gain("one","wait"),
                         n_calls=mean(v["calls"] for v in cells),worst=min(
                             book[t,v["mask"],"one"]["elapsed"]-v["elapsed"] for v in cells))


def shifted(params,slow_site,ratio):
    """Synthetic past only. No modification to this mission or first GPT offer."""
    from copy import deepcopy
    src,flags=deepcopy(params)
    h=src[1]
    field=controls(src[0])["inspection"].first
    primary=[r for r in h["two_views"] if r["field"]==field and r["n"]==4]
    h["two_views"]=[r for r in h["two_views"] if not (r["field"]==field and r["n"]==4)]
    for i in range(6+6*ratio):
        target=slow_site if i<6 else 4
        h["two_views"].append(dict(primary[0],block="synthetic-%d"%i,
                   outcome=[1 if j==target else 4 for j in range(1,5)],status="complete",
                   duration=1.3+(10.5 if i<6 else 2.7),write_s=1.3))
    return src,dict(flags,paired_follow_window=True)


def revisit(previous):
    """Repeat only changed decisions. Keep the old comparison as recorded."""
    params,via=setup()
    src,flags=params
    for label,phase,clock in time_inputs():
        for m in sorted(set(design()[83])):
            v=trial((src,dict(flags,paired_follow_window=True)),via,m,phase,clock,"automatic")
            yield dict(history="observed",target=None,ratio=None,when=label,**v)
    # Counterexamples include all placements and all ratios explored,
    # including dense, reversed and misleading cases. A separate grouping
    # history stays fixed. The changed prior affects in-flight decisions only.
    for site in range(1,5):
        for ratio in (1,2,3,5):
            fixture=shifted(params,site,ratio)
            for arm in ("automatic","one"):
                for k in range(1,5):
                    m="".join(str(int(j==k)) for j in range(1,5))
                    v=trial(fixture,via,m,"group-tail",Camera,arm)
                    yield dict(history="constructed",target=site,ratio=ratio,when="group-tail",**v)


def feedback(data,previous):
    old={(v["when"],v["mask"]):v for v in previous if v["arm"]=="automatic"}
    if len(old)!=112 or len(data)!=240:
        raise ValueError("Incomplete development grid")
    ordinary=[e for e in data if e["history"]=="observed"]
    if len(ordinary)!=len(old) or {(r["when"],r["mask"]) for r in ordinary}!=set(old):
        raise ValueError("Missing controlled futures")
    for v in data:
        if not v["complete"] or v["missing"] or v["thin"] or v["clipped"]:
            raise ValueError("Incomplete response or physical evidence")
    for label,_,_ in time_inputs():
        group=[v for v in ordinary if v["when"]==label]
        if len({(v["action"],v["next_site"]) for v in group})!=1:
            raise ValueError("Changed plan before seeing a reply")
        ref=[old[label,v["mask"]] for v in group]
        yield dict(history="observed",target=None,ratio=None,clock=label,open=len(group),
            first=group[0]["action"],second=group[0]["next_site"],rechecks=sum(v["quotes2"]>1 for v in group),
            before_s=mean(v["elapsed"] for v in ref),after_s=mean(v["elapsed"] for v in group),
            changed=sum(v["next_site"]!=w["next_site"] for v,w in zip(group,ref)),
            cpu_ms=mean(v["cpu_ms"] for v in group),when_matching=None,when_reversed=None,
            worst=None,remote=sum(v["remote"] for v in group))
    for t,r in product(range(1,5),(1,2,3,5)):
        def items(arm):
            return {v["mask"]:v for v in data if v["target"]==t and v["ratio"]==r and v["arm"]==arm}
        a,b=items("one"),items("automatic")
        if len(a)!=4 or a.keys()!=b.keys() or len({(v["action"],v["next_site"]) for v in b.values()})!=1:
            raise ValueError("Missing placements or anticipation")
        gain={m.index("1")+1:a[m]["elapsed"]-b[m]["elapsed"] for m in a}
        v=next(iter(b.values()))
        yield dict(history="constructed",target=t,ratio=r,clock="group-tail",open=4,
            first=v["action"],second=v["next_site"],rechecks=sum(y["quotes2"]>1 for y in b.values()),
            before_s=mean(y["elapsed"] for y in a.values()),after_s=mean(y["elapsed"] for y in b.values()),
            changed=sum(bool(y["next_site"]) for y in b.values()),cpu_ms=mean(y["cpu_ms"] for y in b.values()),
            when_matching=gain[t],when_reversed=mean(val for key,val in gain.items() if key!=t),
            worst=min(gain.values()),remote=sum(y["remote"] for y in b.values()))


def missing_order(old):
    params,via=setup()
    tapes={t:(phase,clock) for t,phase,clock in time_inputs()}
    for v in old:
        if v["arm"]=="first-legal" and v["remote"]:
            label=v["when"]
            p,c=tapes[label]
            yield dict(when=label,**trial(params,via,v["mask"],p,c,"same-order"))


def same_order(old,extra):
    keep={(v["when"],v["mask"]):v for v in old if v["arm"]=="first-legal"}
    loss={(v["when"],v["mask"]):v for v in old if v["arm"]=="lose-photo"}
    paired={(v["when"],v["mask"]):v for v in extra}
    if len(paired)!=len(extra) or set(paired)!={k for k,r in keep.items() if r["remote"]}:
        raise ValueError("Incomplete evidence control")
    values=[]
    for k,r in keep.items():
        base=loss[k]
        off=paired.get(k,base)
        if (off["remote"] or not off["complete"] or off["thin"] or off["missing"] or off["clipped"]
                or any(off[z]!=r[z] for z in ("release","next_site","action","calls","widths","fields"))
                or off["shots"]-r["shots"]!=r["remote"]
                or off["legs"].count("D4")-r["legs"].count("D4")!=r["remote"]):
            raise ValueError(("Mismatch outside retention",k,r["legs"],off["legs"]))
        values.append(dict(clock=k[0],through_other_job=base["release"]!=r["release"],
                        used=r["remote"],gain=off["elapsed"]-r["elapsed"],leg=off["travel"]-r["travel"],
                        blocked=off["wait"]-r["wait"],order=base["elapsed"]-off["elapsed"],
                        more_images=off["shots"]-r["shots"]))
    for label in ("all",*(t[0] for t in time_inputs())):
        for c in ("all","used","unchanged","reordered"):
            items=[q for q in values if label in ("all",q["clock"]) and
                   (c=="all" or q["used"] and (c=="used" or (c=="reordered")==q["through_other_job"]))]
            if items:
                yield dict(clock=label,cases=c,count=len(items),
                        **{k:mean(v[k] for v in items) for k in
                           ("gain","leg","blocked","order","more_images")},
                        worst=min(v["gain"] for v in items),peak=max(v["gain"] for v in items))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--reprice",type=Path)
    mode.add_argument("--isolate",type=Path)
    args=p.parse_args()
    path=args.prefix.with_suffix(".jsonl")
    prior=lines(args.reprice or args.isolate) if args.reprice or args.isolate else None
    if prior is not None:
        list(compare(prior))
    if not args.read:
        with path.open("x") as f:
            for r in (revisit(prior) if args.reprice else missing_order(prior) if args.isolate else run()):
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    items=lines(path)
    data=list(feedback(items,prior) if args.reprice else same_order(prior,items) if args.isolate else compare(items))
    if args.isolate:
        save(args.prefix,"SAME_ORDER",data)
    elif args.reprice:
        save(args.prefix,"RESIDUAL",({k:v for k,v in i.items() if k not in ("worst","remote")} for i in data))
        save(args.prefix,"REVERSAL",data)
    else:
        save(args.prefix,"LINK",data)
    print(len(items),"checked")
