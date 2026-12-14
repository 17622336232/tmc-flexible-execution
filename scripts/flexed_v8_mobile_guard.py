"""Test revised admission against sealed, local measurements with NO dispatch.

The survey population is selected from recorded advances; outputs at the
pending call and later calls cannot set a price or authorize a dispatch.
Counts are local decision opportunities, not predicted completed flights.
"""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter
import json

from research.flexed_v8.history import digest
from research.flexed_v8.inbound import capacity,hops,dispatch_order,tail_order
from research.flexed_v8.mobile import select
from research.flexed_v8.referee import read,lines
from research.flexed_v8.survey_reserve import reserve
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_profile import BASE,replay
from scripts.flexed_v8_mobile_limits import limits
from scripts.flexed_v8_mobile_recourse import boundaries
from scripts.flexed_v8_mobile_reserve import explore


def serial_bound(s,target,opt):
    """Counterpart with final confirmation, no overlap on a two-leg D.

    This is deliberately a diagnostic. It does not validate a real departure.
    """
    move,pic,ask,home,v=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    first=dispatch_order(s,target)
    if not first:
        raise ValueError("Not a mandatory next observation")
    pending=tuple(k for k in first if k.startswith("S"))
    def charge(route,live=False):
        t=travel=n=0
        for j,k in enumerate(route):
            read=max(0,ask-s.age) if j==0 and live else ask
            n+=int(j!=0 or not live)
            t+=read+v
            if j+1<len(route):
                steps=1 if live and not j else hops(k,route[j+1])
                travel+=steps*move
                collect=steps*(move+v)+pic
                t+=collect if steps>1 else max(0,collect-read)
        return t,travel,n
    front=charge(first,True)
    vals=[]
    for bits in product((True,False),repeat=len(pending)):
        due=tail_order(s,dict(zip(pending,bits)),first)
        steps=hops(first[-1],due[0]) if due else 0
        t,m,n=charge(due)
        vals.append((front[0]+steps*(move+v)+(pic if due else 0)+t+home+pic+ask+2*v+2*move+2*pic+ask+4*v,
                     front[1]+steps*move+m+home+2*move,front[2]+n+2))
    t,m,n=map(max,zip(*vals))
    return dict(seconds=t,motion=m,sends=n,ok=t<s.remaining and m<s.motion_left and n<=s.sends)


def slot_floor(s,target):
    """One possible branch is enough to disprove a particular reserve.

    All pending fronts turn positive. Enumerate every contiguous partition
    into already permitted single and two-front packets. For one pending
    singleton reserve a retry. Any pair reserves three dropped fields.
    Final submission may have been revoked. Never issue a hypothetical job.
    """
    first=dispatch_order(s,target)
    unanswered=[k for k in first[1:] if k.startswith("S")]
    due=sum("D"+k[1:] not in s.facts and (k not in s.facts or s.facts[k] is True)
            for k in s.order)
    if s.at.startswith("D"):
        due-=1
    def covers(xs):
        if not xs:
            yield ()
            return
        for size in (1,2):
            if len(xs)<size or (size==2 and hops(*xs[:2])!=1):
                continue
            for rest in covers(xs[size:]):
                yield (size,)+rest
    layouts=list(covers(unanswered))
    charges=[len(plan)+due+(3 if 2 in plan else 1)+1 for plan in layouts]
    return dict(required=min(charges),available=s.sends,partitions=len(layouts),
                possible_details=due,blocked=min(charges)>s.sends)


def source_prefix(ep,step,cutoff):
    grant=False
    robot=ep/"private/robot"
    with (robot/"scheduler.jsonl").open() as stream:
        for line in stream:
            e=json.loads(line)
            if e["event"]=="selection" and e["step"]==step:
                break
            if e["event"]=="work-update" and e["call"]<step:
                grant=bool(e.get("on_owed"))
    times=[]
    with (robot/"model_calls.jsonl").open() as src:
        for i in range(1,step):
            r=json.loads(next(src))
            if r["return_monotonic_seconds"]>cutoff or r.get("error"):
                raise ValueError("Future or failed answer in history")
            times.append((r["input"]["geometry"]["station"],r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]))
    return grant,times


def prefix_diagnostic(ep):
    loc=ep/"private/robot/scheduler.jsonl"
    if digest(loc)!=read(ep/"digests.json")["private/robot/scheduler.jsonl"]:
        raise ValueError("Changed dispatch journal")
    rows=[]
    paired=set()
    for event in lines(loc):
        if event["event"]=="paired-input":
            paired.add(event["step"])
        if event["event"]!="advance" or event["step"] in paired:
            continue
        step=event["step"]
        opt,s,prices,old=replay(ep,step)
        target=event["site"]
        if target!=old["target"] or s.at!=event["origin"]:
            raise ValueError("Changed original decision")
        grant,times=source_prefix(ep,step,event["sent"])
        before=serial_bound(s,target,opt)
        proof=capacity(s,target,opt)
        floor=slot_floor(s,target)
        if proof["ok"] and floor["blocked"]:
            raise ValueError("Inconsistent joint request reserve")
        # Replace only the older receipt interval convention, using the
        # previously accepted sources already reconstructed by replay().
        exact=[]
        start=0
        for site,d in prices.feedback:
            j=next(j for j in range(start,len(times)) if times[j][0]==site)
            exact.append(times[j])
            start=j+1
        prices.feedback=exact
        start=perf_counter()
        new=select(s,prices,opt,"flexed",can_defer=grant or not opt.get("reconsider_owed"))
        ms=1000*(perf_counter()-start)
        alternative=None
        if s.at.startswith("S"):
            # Test eligibility for a pair at the next named site separately
            # from its price. Before dispatch, the current token was unspent.
            state=replace(s,sends=s.sends+1,age=0.)
            alternative={mode:reserve(state,dict(opt,retained_sources=mode=="retained"))
                         for mode in ("return","retained")}
        rows.append(dict(group=ep.parent.name,arm=ep.name,step=step,at=s.at,target=target,
              original=old["selected"],motion_left=s.motion_left,time_left=s.remaining,clock_count=len(exact),
              available=s.sends,serial=before,joint=proof,slot_floor=floor,authorized=grant,
              chosen=new["selected"],reason=new["why"],compute_ms=ms,alternative=alternative))
    return rows


def inspect(groups):
    rows=[row for g in groups for row in prefix_diagnostic(BASE/g/"flexed")]
    prices=[q["compute_ms"] for q in rows]
    pairs=[q["alternative"] for q in rows if q["alternative"]]
    return dict(rows=rows,positions=len(rows),serial=sum(q["serial"]["ok"] for q in rows),
        joint=sum(q["joint"]["ok"] for q in rows),floor_blocked=sum(q["slot_floor"]["blocked"] for q in rows),
        changed=[(q["group"],q["at"]) for q in rows if q["joint"]["ok"] and not q["serial"]["ok"]],
        advancing=sum(q["chosen"]!="wait" for q in rows),median_ms=median(prices),max_ms=max(prices),
        budget_overruns=sum(q["reason"]=="calculation-limit" for q in rows),
        pair_eligible={mode:sum(q[mode]["ok"] for q in pairs) for mode in ("return","retained")},
        caveat="Only historical issued, unpaired advance states. The rest of a changed trajectory was not replayed.")


def check(opt):
    result=dict(standing=limits(opt,True),revoked=limits(opt,False),later=boundaries(opt),
                retained=explore(opt,buffered=True),ordinary=explore(opt,buffered=False))
    for key,row in result.items():
        if any(row.get(name) for name in ("unsafe","lost","false_accept","false_reject",
                     "violations","wrong_admission","wrong_rejection")):
            raise ValueError(("Guard failed",key,row))
    return result


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("groups",nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bounds",action="store_true")
    args=parser.parse_args()
    report=inspect(args.groups)
    print({k:v for k,v in report.items() if k!="rows"},flush=True)
    if args.bounds:
        report["boundaries"]=check(read(BASE/args.groups[-1]/"registration.json")["config"]["policy"])
    write(args.out,dict(report,program=digest(Path(__file__)),groups=args.groups))
