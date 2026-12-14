"""Independent event expansion of the second-survey contingency.

No service, hidden answers or real-world devices. The simulator owns its
future bits. Its route interpreter can see only actually released fields.
"""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import combinations,product
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from research.flexed_v8.mobile import State
from scripts.flexed_v8_diagnostics import write
from research.flexed_v8.survey_reserve import reserve,load


def simulate(state,opt,results,unknown,errors_at=None,*,sent=False,buffered=False):
    """Two event clocks, and one motion or shutter operation at a time."""
    m=opt["move_bound"]
    pic=opt["photo_bound"]
    ask=opt["service_bound"]
    check=opt["check_bound"]
    now=travel=attempts=0
    actual=dict(state.facts)
    order=list(state.order)
    queue=[k for k in order if k not in actual]
    at=state.at
    log=[]
    misses=dict(errors_at or {})
    def visit(k,returning=False):
        nonlocal at,travel,now
        if k.startswith("D") and actual.get("S"+k[1:]) is not True:
            raise AssertionError("Approach before confirmed positive")
        if k!=at:
            hops=max(1,abs(int(k[1:])-int(at[1:]))+int(k.startswith("D")))
            now+=hops*(m+check)
            travel+=hops*m
        at=k
        now+=pic
        log.append(("visit",k,returning))
    def issue(keys,active=False):
        nonlocal attempts
        if len(keys)>1 and any(k.startswith("D") for k in keys):
            raise AssertionError("No simultaneous conditional reading")
        attempts+=int(not active)
        log.append(("request",tuple(keys)))
        return now+(max(0,ask-state.age) if active else ask)
    def next_job(pending=None):
        for j in sorted(order,key=lambda k:int(k[1:]),reverse=True):
            if j not in actual:
                return j
            d="D"+j[1:]
            if actual[j] and d not in actual and d!=pending:
                return d
        return "H"
    # A packet may be in flight at entry. All other photos are paid on
    # their respective route before the request is issued.
    first=True
    while queue:
        packet=queue[:2]
        del queue[:2]
        airborne=first and sent
        if not airborne and len(packet)==2:
            visit(packet[1])
        complete=issue(packet,airborne)
        if queue:
            visit(queue[0])
        now=max(complete,now)+check
        for k in packet:
            if k not in unknown:
                actual[k]=results[k]
        first=False
    spare_limit=3-len(unknown)
    prepared=None
    while next_job()!="H":
        k=next_job()
        if prepared!=k:
            visit(k)
        prepared=None
        spares=[]
        while True:
            complete=issue([k])
            if k.startswith("D") and at==k:
                proposed=next_job(pending=k)
                if proposed!="H" and abs(int(proposed[1:])-int(k[1:]))<=1:
                    if buffered:
                        for j in range(spare_limit):
                            if actual.get("S"+k[1:]) is not True:
                                raise AssertionError("Unreleased spare")
                            now+=pic+check
                            spares.append((k,j))
                            log.append(("reserve",k,j))
                    visit(proposed)
                    prepared=proposed
            now=max(now,complete)+check
            if misses.get(k,0):
                misses[k]-=1
                spare_limit-=1
                if buffered and at!=k:
                    if not spares or spares[-1][0]!=k:
                        raise AssertionError("Missing retained evidence")
                    log.append(("spare-read",)+spares.pop())
                    continue
                visit(k,True)
                prepared=None
                continue
            actual[k]=results[k] if k.startswith("S") else "synthetic-id"
            break
    if any(misses.values()):
        raise ValueError("Failure placed on an unissued question")
    if any(site not in actual or actual[site] and "D"+site[1:] not in actual for site in order):
        raise AssertionError("Incomplete return")
    now+=opt["home_bound"]+check
    travel+=opt["home_bound"]
    now+=pic
    now=issue([])+check
    return (now,travel,attempts),log


def explore(opt,*,small=False,buffered=False):
    counters=dict(states=0,assignments=0,missed_masks=0,repair_bursts=0,violations=0,
                  boundary_cases=0,wrong_admission=0,wrong_rejection=0,agree_first_action=0)
    for n in ((4,) if small else (4,5,6)):
        order=tuple("S%d"%(j+1) for j in range(n))
        for begin in range(n-3):
            for flags in product((False,True),repeat=begin):
                key=order[begin]
                early=dict(zip(order[:begin],flags))
                remaining=tuple(k for k in order if k not in early)
                for sent in (False,True):
                    # The calculation cap is not a physical resource. Remove
                    # it for checking the complete finite witness only.
                    use=dict(opt,compute_ms=3000,retained_sources=buffered)
                    state=State(order,early,remaining[int(sent)],.1 if sent else 0.,3000.,30,3,500.)
                    cert=reserve(state,use,sent=sent)
                    if buffered and not cert.get("protect_before_departure"):
                        # The roomy initial call can use either. Force the
                        # alternative on its own boundary, with no loosened limit.
                        state=replace(state,motion_left=cert["motion"]-.01)
                        cert=reserve(state,use,sent=sent)
                    if not cert["ok"]:
                        raise AssertionError(cert)
                    counters["states"]+=1
                    prefix=None
                    greatest=[0,0,0]
                    for outcome in product((False,True),repeat=len(remaining)):
                        truth=dict(zip(remaining,outcome))
                        counters["assignments"]+=1
                        for width in range(4):
                            for missing in combinations(remaining,width):
                                counters["missed_masks"]+=1
                                (seconds,move,asks),trace=simulate(state,use,truth,missing,sent=sent,buffered=buffered)
                                bound=load(state,use,remaining,sent,outcome,missing,buffered=buffered)
                                greatest=[max(x,y) for x,y in zip(greatest,bound)]
                                order_end=next(i for i,v in enumerate(trace)
                                    if v[0]=="request" and v[1]==tuple(remaining[-2:] if len(remaining)%2==0 else remaining[-1:]))
                                if prefix is None:
                                    prefix=trace[:order_end+1]
                                if trace[:order_end+1]!=prefix:
                                    raise AssertionError("Anticipated an unresolved label")
                                counters["agree_first_action"]+=1
                                if (max(seconds-bound[0],move-bound[1],asks-bound[2])>1e-6
                                        or abs(asks+3-width-bound[2])>1e-6):
                                    raise AssertionError((bound,seconds,move,asks))
                                if width==3:
                                    continue
                                # The state after a repair is the same post-read
                                # boundary. Enumerate each place where remaining
                                # failures could occur, including a return leg.
                                unpaid={entry[1][0] for entry in trace[order_end+1:]
                                        if entry[0]=="request" and entry[1]}
                                for site in unpaid:
                                    values,_=simulate(state,use,truth,missing,{site:3-width},sent=sent,buffered=buffered)
                                    counters["repair_bursts"]+=1
                                    if any(x>y+1e-6 for x,y in zip(values,bound)):
                                        counters["violations"]+=1
                    levels=[cert["seconds"],cert["motion"],cert["sends"]]
                    if max(abs(x-y) for x,y in zip(levels,greatest))>1e-6:
                        raise AssertionError("Wrong resource maximum")
                    for axis in range(3):
                        for offset in (-1,0,1):
                            z=levels[:]
                            z[axis]+=offset
                            for other in (0,1):
                                if axis!=other:
                                    z[other]+=.001
                            v=replace(state,remaining=z[0],motion_left=z[1],sends=z[2])
                            got=reserve(v,use,sent=sent)["ok"]
                            counters["boundary_cases"]+=1
                            should=offset>0 or (axis==2 and offset==0)
                            counters["wrong_admission"]+=int(got and not should)
                            counters["wrong_rejection"]+=int(not got and should)
    return counters


def counterfactual(groups):
    """Rebuild each old pre-ask checkpoint, never the unissued result."""
    from scripts.flexed_v8_mobile_profile import BASE,replay
    from research.flexed_v8.pair_schedule import select
    from research.flexed_v8.referee import lines
    result=[]
    for group in groups:
        folder=BASE/group
        reg=read(folder/"registration.json")
        for method in ("flexed","without-history"):
            episode=folder/method
            files=read(episode/"digests.json")
            path=episode/"private/robot/scheduler.jsonl"
            if digest(path)!=files["private/robot/scheduler.jsonl"]:
                raise ValueError("Changed choice record")
            if digest(Path(reg["config"]["history"]))!=reg["files"][reg["config"]["history"]]:
                raise ValueError("Changed earlier prior")
            for entry in lines(path):
                if entry["event"]!="survey-choice":
                    continue
                step=entry["step"]
                if entry["selected"]!="single":
                    raise ValueError("This comparison only covers previous single-read traces")
                # replay stops at dispatch, before the first answer to this
                # survey. Roll back the send token and use the shorter clock
                # left at dispatch, never the actual length of this service.
                opt,s,c,_=replay(episode,step)
                before=replace(s,sends=s.sends+1,age=0.)
                old=select(before,c,dict(opt,packet_reserve=False),method)
                new=select(before,c,dict(opt,packet_reserve=True),method)
                if (entry["pending"]!=s.work() or entry["at"]!=s.at or entry["why"]!=old["why"]
                        or entry["selected"]!=old["selected"] or entry["proof"]!=old["proof"]):
                    raise ValueError("Could not reproduce earlier decision")
                result.append(dict(group=group,method=method,step=step,at=s.at,
                                 seconds=s.remaining,sends=before.sends,motion=s.motion_left,
                                 previous=old,alternative=new,source=digest(path)))
    return result


def main():
    ap=ArgumentParser()
    ap.add_argument("--config",type=Path,default=Path("config/flexed_v8_mobile_08.json"))
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--old-groups",nargs="*",default=[])
    args=ap.parse_args()
    values=explore(read(args.config)["policy"])
    changes=counterfactual(args.old_groups)
    write(args.out,dict(summary=values,program=digest(Path(__file__)),prefixes=changes,
        implementation=digest(Path("research/flexed_v8/survey_reserve.py")),
        mode="Synthetic timing envelope and recorded prefix decisions. No dispatch or imputed success."))
    for r in changes:
        new=r["alternative"]
        if new["selected"]!=r["previous"]["selected"]:
            print(r["group"],r["method"],r["at"],r["sends"],new["why"],new.get("value",{}).get("gain_s"))
    print(values)
    if any(values[k] for k in ("violations","wrong_admission","wrong_rejection")):
        raise ValueError("Non-conforming witness")


if __name__=="__main__":
    main()
