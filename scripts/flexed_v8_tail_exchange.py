"""Preserve each received question. Exchange cost vectors only in a labelled control."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from dataclasses import replace
from csv import DictReader
from functools import lru_cache
from itertools import combinations
from math import fsum,isfinite
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8.program_evidence import verify,terminal,canonical,Incomparable,check
from scripts.flexed_v8_order_receipts import (read_archived,config,root,read,lines,
      digest,motion,order,instruction,study,SITES,controls,save)
from scripts.flexed_v8_program_order import ROLES,TERMS
from scripts.flexed_v8_order_tape import (feed,entry,mission,Routes,Camera,
              paired_choice,controller,reserve,initial,predetermined)

LOCK="1b5afc2d2fda4a9c5ec1b4d283b840cd412ad56c54e02013de69a7d2f26f652a"
EXTRA="18e303f6b1994a020b2af411c7fd4cfec1e03816ebcb65d649b9193381fc0b7c"
FIRST="6455b348ca6cd351880f9d4317ac2f2ce1c6947d15edde643c224ac0738be341"
SECOND="2ffac8badf9bf81017892e38c6de4a1bda3624d359485b28678e588042b014da"
LEG="a138e5be1e61f6ee351424b48be2984344f8e4c8d5e19275b78b650a05ad7e95"


def reports():
    if digest(Path("docs/FLEXED_V8_TAIL_EXCHANGE.md"))!=LOCK:
        raise ValueError("Changed scope")
    pairs={}
    for name in ("JOINT","FIELD"):
        with Path("docs/FLEXED_V8_"+name+"_METRICS.csv").open() as f:
            for r in DictReader(f):
                k=int(r["group"][-2:]),r["method"]
                if k in pairs:
                    raise ValueError("Repeated flight")
                pairs[k]=r
    if set(pairs)!={(n,a) for n in range(74,88) for a in ("original","flexed","srdrone","typefly")}:
        raise ValueError("Changed denominator")
    return pairs


def parts(slots,moves):
    """Union post-opening physical time with on-the-wire service, only once."""
    check(all(a<b and isfinite(b-a) for a,b in moves) and
          all(u[1]<=v[0] for u,v in zip(moves,moves[1:])) and
          all(u.end<=v.start for u,v in zip(slots,slots[1:])),"bad-clock")
    travel=fsum(b-a for a,b in moves)
    pre=fsum(s.pre for s in slots)
    full=pre+fsum(s.cost for s in slots)
    def intersects(t,u):
        return fsum(max(0.,min(u,b)-max(t,a)) for a,b in moves)
    shared=fsum(intersects(s.start,s.end) for s in slots)
    # Body actions may start only after the request was released.
    check(not any(intersects(s.start,s.sent)>1.e-6 for s in slots),"prewrite-action")
    secondary=[s for s in slots if s.views[0].startswith("D")]
    details=fsum(s.pre+s.cost for s in secondary)
    free=fsum(intersects(s.sent,s.end) for s in secondary)
    return dict(body_s=travel,setup_s=pre,price_s=full,front_s=full-details,
                detail_s=details,overlap_s=shared,detail_overlap_s=free,
                net_s=full-shared,subtotal_s=travel+full-shared)


def eligible(n,a):
    cfg=config(n)
    t=n+7 if n<81 else n
    ref=study(t)
    check(all(cfg.get(k)==ref.get(k) for k in TERMS),"different-contract")
    spec=controls(ref)["inspection"]
    check(not getattr(spec,"single_target",False),"stops-on-identity")
    flight,photo,file=read_archived(root(n)/a)
    jobs=lines(file("private/robot/model_calls.jsonl"))
    log=[e for e in lines(file("private/robot/scheduler.jsonl")) if e["event"]=="receipt"]
    acks={r["call"]:r for r in log}
    check(len(log)==len(acks) and set(acks)==set(range(1,1+len(jobs))),"missing-ack")
    slots,values,facts=verify(jobs,acks,spec,cfg["instruction"],instruction(spec),SITES,photo)
    signed=read(file("result.json"))
    check("report" in signed and signed["terminal"]["station"]=="H","no-home-report")
    report=read(file("private/robot/report.json"))
    check(canonical(report)==canonical(signed["report"]),"different-report")
    released=terminal(spec,SITES,values,facts,report)
    modes=[p for p in ROLES if [list(x.views) for x in slots]==order(p,released)]
    check(bool(modes),"unsupported-question-order")
    moves=motion(flight)
    check(moves[-1][0]>=slots[-1].granted and
          moves[-1][1]<=signed["started"]+signed["elapsed"]<=signed["started"]+cfg["deadline"]
          and len(jobs)<=cfg["per_arm"],"no-verified-termination")
    timeline=lines(file("private/robot/timeline.jsonl"))
    spans=[e for e in timeline if e["event"].startswith("model_request_")]
    check(all(e in spans or (a=="flexed" and e["event"] in
          ("observation_started","observation_finished","action_started","action_finished","report_written"))
          for e in timeline),
          "unknown-event")
    if a=="flexed":
        check(sum(e["event"]=="report_written" for e in timeline)==1 and
              timeline[-1]["event"]=="report_written" and
              moves[-1][1]<=timeline[-1]["monotonic_seconds"]<=signed["started"]+signed["elapsed"],
              "unverified-submission")
    check([(e["step"],e["event"]) for e in spans]==
        [(i,"model_request_"+r) for i in range(1,len(jobs)+1) for r in ("started","finished")],
        "changed-timeline")
    for j,s in enumerate(slots,1):
        start,end=(e["monotonic_seconds"] for e in spans[2*j:2*j+2])
        check(start<=s.start<s.end<=end and s.pre<=s.start-start+1.e-6 and
              not any(a<s.start and b>start for a,b in moves),"unverified-setup")
    details={}
    for job,s in zip(jobs[1:],slots):
        if not s.views[0].startswith("D"):
            continue
        v,=s.views
        check(v not in details,"repeated-secondary")
        data=job["input"]
        details[v]=dict(image=job["image_sha256"],records=canonical(data["records"]),
               actions=canonical(data["recent_actions"]),history=canonical(data["view_history"]),
               clock=canonical(data["execution_clock"]),full=canonical(data))
    metrics=parts(slots,moves)
    opening=spans[1]["monotonic_seconds"]-spans[0]["monotonic_seconds"]
    lead=max(0.,spans[1]["monotonic_seconds"]-next(x["t"] for x in flight if x["event"]=="move_start"))
    remainder=signed["elapsed"]-metrics["subtotal_s"]-opening+lead
    check(0<=lead<=opening and remainder>=-.0001,"incomplete-billing")
    return dict(template=t,forms=modes,released=released,facts=facts,slots=slots,details=details,
            meta=dict(metrics,opening_s=opening,lead_s=lead,other_s=remainder,terminal_s=signed["elapsed"]))


def different(a,b):
    return (a["slots"][0].width,b["slots"][0].width) in ((1,4),(4,1))


@lru_cache(None)
def sources():
    records=reports()
    bank={}
    inventory=[]
    for (n,a),r in sorted(records.items()):
        info=dict(task=n,method=a,strict=r["passed"],elapsed=r["elapsed_s"],attempts=r["dispatched"])
        if a=="original":
            info.update(status="ordinary-controller")
        else:
            try:
                x=eligible(n,a)
            except Incomparable as e:
                info.update(status=str(e))
            else:
                if abs(x["meta"]["terminal_s"]-float(r["elapsed_s"]))>1.e-5:
                    raise ValueError("Different signed duration")
                info.update(status="supported",forms=" ".join(x["forms"]),detail_count=len(x["details"]),**x["meta"])
                bank[n,a]=x
        inventory.append(info)
    pairs=[]
    for n in range(74,88):
        for a,b in combinations(sorted(i for k,i in bank if k==n),2):
            left,right=bank[n,a],bank[n,b]
            if not different(left,right):
                continue
            if left["slots"][0].width==4:
                a,b,left,right=b,a,right,left
            compatible=canonical(left["facts"])==canonical(right["facts"])
            tag=left["details"]
            matches=set(tag)&set(right["details"])
            overlap={f:sum(tag[v][f]==right["details"][v][f] for v in matches)
                       for f in ("records","history","actions","clock","image","full")}
            diff={k:left["meta"][k]-right["meta"][k] for k in ("subtotal_s","detail_s","net_s","terminal_s")}
            pairs.append(dict(task=n,single=a,group=b,matched=compatible,
                  joint_details=len(matches),**overlap,**diff))
    return bank,inventory,pairs


def audit(prefix):
    bank,records,pairs=sources()
    cols=list(dict.fromkeys(k for row in records for k in row))
    save(prefix,"SUPPORT",[{k:r.get(k) for k in cols} for r in records])
    if pairs:
        save(prefix,"PAIRS",pairs)
    print(Counter(r["status"] for r in records))
    print([(r["task"],r["single"],r["group"],r["matched"]) for r in pairs])


def variants():
    bank,_,fits=sources()
    by_task=defaultdict(set)
    for v in fits:
        if v["matched"]:
            by_task[v["task"]].update((v["group"],v["single"]))
    for n,arms in sorted(by_task.items()):
        for a in sorted(arms):
            row=bank[n,a]
            # For zero-detail cases the admitted data alone say nothing
            # about the unrealised order. Keep the logged normal program.
            role=preference(n,a,row)
            choices=sorted(arms) if row["details"] else [a]
            for donor in choices:
                for tactic in ("wait","required","learned"):
                    yield n,a,role,donor,tactic


def preference(n,a,row):
    forms=row["forms"]
    if a=="flexed":
        events=lines(root(n)/a/"private/robot/scheduler.jsonl")
        act=[e for e in events if e.get("stage")=="pending"]
        # Only identify the historical control for the *experiment*.
        # It never enters the price or a live candidate by task number.
        kind="batch" if row["slots"][0].width==4 else (
              "stream" if any(e.get("delayed") for e in act) else "immediate")
        order=tuple(act[-1]["incumbent"]["follow"])
        if kind=="immediate":
            tag=kind
        else:
            tag=kind+("-asc" if order==tuple(sorted(order)) else "-desc")
            check(order==tuple(sorted(order,reverse=tag.endswith("desc"))),"unknown-order")
    else:
        from scripts.flexed_v8_order_recheck import combine
        d=Path("outputs/flexed-v8/program-order-01")
        trace=combine(d/"policy01.jsonl",lines(d/"repeat01.jsonl"))
        rec,=[r for r in trace if (r["task"],r["arm"])==(n,a)]
        tag=rec["policy"]
    check(tag in forms,"incompatible-program")
    return tag


def assign(mode):
    if not mode.startswith("stream"):
        return initial(mode)
    def choose(p,f,s,c,opt,scope,*,delayed=False):
        start=perf_counter()
        budget=opt["compute_ms"]*.001
        follow=tuple("D"+k[1:] for k in (p.order[::-1] if mode.endswith("desc") else p.order))
        if (delayed or not p.delay or not scope.defer or p.order!=SITES or p.batch or p.named
                or p.combine_follow or p.priority or follow!=p.follow and not p.follow_open):
            raise ValueError("no-stream-delegation")
        stream=replace(p,follow=follow)
        proofs=[]
        for q,delay in ((p,False),(stream,True)):
            paths={q.route({},w,delay) for w in q.active_bits({})}
            proofs.append(reserve(paths,replace(f,seconds=f.seconds-budget),c.goals,opt,until=start+budget))
        if not all(v["ok"] for v in proofs) or perf_counter()>=start+budget:
            raise ValueError("unproven-stream")
        return dict(selected="each",preferred="each",changed=True,set_deferred=True,
                 reference=proofs[0],proof=proofs[1],return_order=follow,
                 why="fixed-deferred-program",compute_s=perf_counter()-start)
    return choose


def required(p,known,later,frame,schema,costs,opt,age,allowed,*,stored=(),until=None,remote=None):
    args=p,known,later,frame,schema,costs,opt,age,allowed
    kwargs=dict(stored=stored,until=until,remote=remote)
    choice=predetermined("advance")(*args,**kwargs)
    if choice["selected"]=="W":
        return choice
    if any(p.route(known,w,later)[1:2]!=(choice["visits"],) for w in p.active_bits(known)):
        return predetermined("wait")(*args,**kwargs)
    return choice


def substitute(slots,clock):
    """Exchange only the clock, never facts, views, or an observation identifier."""
    bank={s.views:s for s in clock if s.views[0].startswith("D")}
    target=list(slots)
    for i,x in enumerate(slots):
        if x.views[0].startswith("D"):
            y=bank.pop(x.views)
            target[i]=replace(x,start=y.start,sent=y.sent,end=y.end,pre=y.pre,granted=y.granted)
    if bank:
        raise ValueError("Different outstanding items")
    return target


@lru_cache(None)
def context(n):
    bank=sources()[0]
    k=bank[n,"flexed"]["template"]
    # Prior to the first layout of the same program family. No posterior of this flight.
    plans,_,_=prior_controls()
    (cfg,h,_,clocks),stops=plans[k]
    return cfg,dict(h),entry(n,"flexed",protocol=config),clocks,stops


@lru_cache(None)
def prior_controls():
    from scripts.flexed_v8_order_tape import prepare
    return prepare(Path("outputs/flexed-v8/program-order-01"))


def restrict_last(selector,log):
    def choose(p,known,later,frame,schema,costs,opt,age,allowed,*,stored=(),until=None,remote=None):
        args=p,known,later,frame,schema,costs,opt,age,allowed
        kwargs=dict(stored=stored,until=until,remote=remote)
        v=selector(*args,**kwargs)
        if (not later or stored or remote is not None or set(known)!=set(p.order[:-1]) or
                p.next(known,later)!=p.order[-1:] or not v["selected"].startswith("G")):
            return v
        target=v["target"]
        if (target not in p.follow or not known.get("S"+target[1:]) or
                any(p.route(known,w,later)[1:2]!=((target,),) for w in p.active_bits(known))):
            return v
        log.append(target)
        return predetermined("wait")(*args,**kwargs)
    return choose


def run_one(job,*,restrict=False):
    n,a,role,donor,arm=job
    d=sources()[0]
    row=d[n,a]
    other=d[n,donor]
    if canonical(row["facts"])!=canonical(other["facts"]):
        raise ValueError("Changed delivery")
    trace=[]
    tape=substitute(row["slots"],other["slots"])
    cfg,h,offer,clocks,stops=context(n)
    shift=Routes(clocks,cfg["transfer"]["scene"],stops)
    result=dict(task=n,source=a,plan=role,clock=donor,tactic=arm,actual_requests=0)
    if restrict:
        result["withheld"]=[]
    def attach(stack,robot):
        robot.flight.platform.fixed_until_movement=True
        stack.enter_context(patch.object(paired_choice,"first_batch",assign(role)))
        selector=dict(required=required,wait=predetermined("wait"),learned=controller.select)[arm]
        if restrict:
            selector=restrict_last(selector,result["withheld"])
        if restrict or arm!="learned":
            stack.enter_context(patch.object(controller,"select",selector))
    def audit(body,cam,report,log,record):
        head,=[e for e in log if e.get("stage")=="grouping"]
        if not head.get("proof",{}).get("ok") or head.get("why")=="changed-before-collection":
            raise ValueError("no-initial-proof")
        actions=[e for e in log if e.get("stage") in ("pending","after-shutter")]
        if any(not o.get("proof",{}).get("ok") for o in actions if o["selected"]!="W"):
            raise ValueError("unproven-advance")
        if abs(cam.wall_seconds-6.-fsum(z.cost+z.pre for z in tape))>1.e-6:
            raise ValueError("missed-service")
        result.update(decisions=[t["selected"] for t in actions],
                     reasons=[v["why"] for v in actions],
                     price_s=cam.wall_seconds-6.,extra_s=fsum(z.cost+z.pre for z in tape
                         if z.views[0].startswith("D")))
    flags=dict(disable_defer=True,disable_second_leg=True,disable_grouping=False,
            onsite_only=True,cover_custody_loss=True,staged_quotes=True,verify_remaining=True,
            retain_explicit=True,require_write=True,use_older_clocks=True,guarded_departure=True)
    try:
        out=mission(cfg,h,offer,clocks,row["released"],"ordinary",flags=flags,
               calendar_class=feed(Camera,row["facts"],tape,trace),route_calendar=shift,
               inspect=audit,setup_control=attach)
        if not out["complete"]:
            raise ValueError("controller-handoff")
        if (out["missing"] or out["thin"] or out["legs"][-1]!="H" or out["elapsed"]>720
            or out["travel"]>240 or out["calls"]!=len(tape)+1 or out["calls"]>14):
            raise ValueError("unsupported-terminal")
        return dict(result,asked=trace,**{k:out[k] for k in ("elapsed","wait","complete","calls",
               "travel","shots","legs","P","G","timely","used","cpu_ms","peak_ms","clipped","overlap")})
    except (AssertionError,ValueError,RuntimeError,IndexError,TimeoutError,KeyError) as e:
        return dict(result,complete=False,error=str(e)[:120],kind=type(e).__name__,asked=trace)


def same_input(path):
    if digest(path)!=FIRST or digest(Path("docs/FLEXED_V8_TAIL_SAME_INPUT.md"))!=EXTRA:
        raise ValueError("Different supplemental design")
    bank=sources()[0]
    for n,a,role,other,act in variants():
        if bank[n,a]["details"] or role.startswith("batch"):
            continue
        second="stream-asc" if role=="immediate" else "immediate"
        if second not in bank[n,a]["forms"]:
            raise ValueError("Different question record")
        yield (n,a,second,other,act)


def final_switch(first,other):
    if (digest(first)!=FIRST or digest(other)!=SECOND or
            digest(Path("docs/FLEXED_V8_FINAL_LEG_SWITCH.md"))!=LEG):
        raise ValueError("Wrong boundary")
    for v in lines(first)+lines(other):
        if (v["plan"].startswith("stream") and v["tactic"] in ("required","learned")
                and v["decisions"][3].startswith("G")):
            yield tuple(v[k] for k in ("task","source","plan","clock","tactic"))


def run(path,resume,first=None,other=None):
    jobs=list(final_switch(first,other) if other else same_input(first) if first else variants())
    old=lines(path) if resume else []
    if [tuple(r[k] for k in ("task","source","plan","clock","tactic")) for r in old]!=jobs[:len(old)]:
        raise ValueError("Different clock intervention")
    if len(old)<len(jobs):
        with path.open("a" if resume else "x") as f:
            for j in jobs[len(old):]:
                print(json.dumps(run_one(j,restrict=bool(other)),allow_nan=False),file=f,flush=True)
    data=lines(path)
    print(len(data),digest(path),Counter(x.get("error") for x in data))


SIGNED="006b4ace93183929d2c481002ef0a76cacc2843cc06669682d3330b19ce012da"


def validate(dest,prefix):
    a,b,c=[dest/("plan0%d.jsonl"%i) for i in (1,2,3)]
    if [digest(f) for f in (a,b,c)]!=[FIRST,SECOND,SIGNED]:
        raise ValueError("Changed trajectory")
    jobs=list(variants())+list(same_input(a))+list(final_switch(a,b))
    records=lines(a)+lines(b)+lines(c)
    def key(r):
        return tuple(r[k] for k in ("task","source","plan","clock","tactic"))
    if jobs!=list(map(key,records)):
        raise ValueError("Changed control assignment")
    primary={}
    stats=[]
    bank=sources()[0]
    for r in records:
        n,arm,held,donor,control=key(r)
        own=bank[n,arm]
        clock=bank[n,donor]
        if (not r["complete"] or r.get("clipped") or r["peak_ms"]>=40 or
              r["calls"]>14 or r["elapsed"]>720 or r["travel"]>240 or r["actual_requests"] or
              r["asked"]!=[list(x.views) for x in own["slots"]] or r["legs"][-1]!="H" or
              abs(r["price_s"]-own["meta"]["front_s"]-clock["meta"]["detail_s"])>1.e-5 or
              abs(r["extra_s"]-clock["meta"]["detail_s"])>1.e-5):
            raise ValueError("Incomplete or changed service")
        modified="withheld" in r
        delta=None
        if modified:
            v=primary[key(r)]
            if (len(r["withheld"])!=1 or v["legs"]!=r["legs"] or
                    v["decisions"][:3]!=r["decisions"][:3] or v["decisions"][4:]!=r["decisions"][4:] or
                    not v["decisions"][3].startswith("G") or r["decisions"][3]!="W" or
                    not all(v[k]==r[k] for k in ("calls","shots","travel","timely","used","asked"))):
                raise ValueError("Another change accompanied the intervention")
            delta=r["elapsed"]-v["elapsed"]
        else:
            if key(r) in primary:
                raise ValueError("Repeated treatment")
            primary[key(r)]=r
        fields=("task","source","plan","clock","tactic","elapsed","wait","price_s","extra_s",
                "travel","calls","shots","overlap","P","G","used","cpu_ms","peak_ms","clipped")
        stats.append(dict({k:r[k] for k in fields},legs=" ".join(r["legs"]),
                          decisions=" ".join(r["decisions"]),withheld=modified,delay=delta))
    save(prefix,"COSTS",stats)
    print("count",len(records),"peak",max(r["peak_ms"] for r in records))
    audit(prefix)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--read",type=Path)
    parser.add_argument("--first",type=Path)
    parser.add_argument("--other",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.read:
        validate(args.path,args.read)
    elif args.audit:
        audit(args.path)
    else:
        run(args.path,args.resume,args.first,args.other)
