"""Factor out permission, motion and service advantages under a common controller."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
from scripts.flexed_v8_integrated import boundaries,lines,digest,save,ARM
from scripts.flexed_v8_integrated_trials import jobs,identity,REMOVAL,GROUPS,design,PAPERS

MODES=tuple(REMOVAL)+PAPERS
REVERSE=("reverse-srdrone","reverse-typefly")


def controls(rows,*,schedule=jobs,treatments=REMOVAL):
    if [identity(x) for x in rows]!=list(schedule()):
        raise ValueError("Invalid registered grid")
    checks=defaultdict(list)
    for r in rows:
        if r["actual_requests"]!=0:
            raise ValueError("Not offline")
        if not r["complete"]:
            continue
        a=r["arm"]
        if (not r["reviewed"] or len(r["observed"])+1!=r["calls"] or
                r["travel"]>240. or r["elapsed"]>720. or r["calls"]>14 or r["legs"][-1]!="H"):
            raise ValueError("Inadequate verification")
        for d in r["decisions_live"]:
            if d["selected"]!="W" and not d["proven"]:
                raise ValueError("Changed without a certificate")
            previous=r["observed"][:d["step"]-2]
            sites={k for group in previous for k in group}
            if set(d["seen"])!=sites or d["group"]!=r["observed"][d["step"]-2]:
                raise ValueError("Changed answer or observation release history")
        if a in treatments:
            if (r["P"] and a in ("unchanged","no-backup") or
                r["G"] and a in ("unchanged","no-forward") or
                r["measurement"].get("deferred") and a in ("unchanged","no-defer") or
                r["width"]!=1 and a in ("unchanged","no-group") or
                r["width"]>1 and not r["measurement"].get("proof")):
                raise ValueError("Control did not match its action")
            if r["used"]>r["P"] or r["timely"]>r["used"]:
                raise ValueError("Adoption without exposure")
            sig=(r["task"],r["phase"],a)
            first=(r["observed"][0],[(d["selected"],d["at"]) for d in r["decisions_live"] if
                                                    d["step"]==2 and d["stage"]=="pending"])
            checks[sig].append((str(first),r.get("clipped",0)))
    for key,vals in checks.items():
        yield dict(task=key[0],clock=key[1],arm=key[2],rows=len(vals),
                distinct=len({a for a,b in vals}),without_overrun=len({a for a,b in vals if not b}),
                clipped=sum(b for a,b in vals))


def compare(rows,*,modes=MODES,reverse=REVERSE,treatments=REMOVAL):
    data=defaultdict(dict)
    for r in rows:
        data[identity(r)[:-1]][r["arm"]]=r
    for cell in data.values():
        if not set(modes)<=set(cell):
            raise ValueError("Missing main comparator")
        # An unavailable reverse permutation means the original program
        # is the existing reference, not a removed arm or selected best.
        for k in reverse:
            if k not in cell:
                cell[k]=cell[k.split("-")[-1]]
    probs={n:Counter(b) for n,b in design().items()}
    groups=defaultdict(list)
    for key,q in data.items():
        n,mask,fixture,clock=key
        for sample,t,c in (("design",0,"all"),("uniform",0,"all"),("design",n,"all"),
                           ("design",0,clock),("design",n,clock),("uniform",n,"all")):
            groups[sample,t,c].append((key,q))
    for (sample,t,c),units in groups.items():
        mass=lambda key:probs[key[0]][key[1]] if sample=="design" else 1
        by=Counter()
        for k,v in units:
            by[k[0]]+=mass(k)
        def elapsed(r):
            return r["elapsed"] if r["complete"] else 720.
        for a in modes+reverse:
            def average(fn):
                return sum(mass(k)*fn(u[a],u["flexed"])/by[k[0]] for k,u in units)/len(by)
            probes=[q[a] for _,q in units]
            def metric(k):
                return average(lambda r,_:r[k]) if all(k in r for r in probes) else None
            def visible(k):
                return sum(x.get(k,0) for x in probes)
            def feature(fn):
                return average(lambda v,_:fn(v)) if all(v["complete"] for v in probes) else None
            yield dict(weight=sample,task=t,clock=c,arm=a,rows=len(units),
                 delivered=visible("complete"),distinct_programs=sum(v["arm"]==a for v in probes),
                 total_s=average(lambda x,_:elapsed(x)),savings=average(lambda x,y:elapsed(x)-elapsed(y)),
                 faster=average(lambda x,y:int(elapsed(y)<elapsed(x))),time20=average(
                     lambda x,y:int(y["complete"] and x["complete"] and elapsed(y)<=.8*elapsed(x))),
                 wait=metric("wait"),calls=metric("calls"),travel=metric("travel"),shots=metric("shots"),
                 wait_gain=average(lambda r,x:r["wait"]-x["wait"]) if all(
                  q[a]["complete"] and q["flexed"]["complete"] for k,q in units) else None,
                 best_first_s=metric("best_first_s"),algorithm_ms=metric("cpu_ms"),P=metric("P"),
                 G=metric("G"),photos_used=metric("used"),early=metric("timely"),
                 width=feature(lambda r:r.get("width",r.get("first_width"))),
                 deferred=feature(lambda r:r["measurement"].get("deferred",0)) if a in treatments else None,
                 primary_groups=sum(r.get("width",r.get("first_width",0))>1 for r in probes),
                 actual_P=visible("P"),actual_G=visible("G"),adopted=visible("used"),
                 timely=visible("timely"),clipped=visible("clipped"),
                 missing=visible("missing"),sparse=visible("thin"))


def intervals(rows):
    for label in ("all","first","next"):
        for arm in ARM:
            data=[r for r in rows if r["arm"]==arm and (label=="all" or
                  label=="first" and 74<=r["group"]<=80 or label=="next" and r["group"]>=81)]
            accepted=[q for q in data if q["received"]]
            opening=[q for q in data if q["opened"]]
            def avg(sample,k):
                non=[x[k] for x in sample if x[k] is not None]
                return mean(non) if non else None
            yield dict(window=label,arm=arm,rows=len(data),opening=len(opening),
                     plan=avg(opening,"service_s"),last_action=sum(q["action_last"] for q in data),
                     lead_ceiling=avg(opening,"text_bound_s"),
                     streamed=sum(q["streamed_s"] is not None for q in data),
                     early=avg(opening,"early_move_s"),available=sum(q["early_move_s"] is not None
                                                                  for q in opening),
                     last_measured=sum(q["latest_measure"] for q in data),accepted=len(accepted),
                     last_mean_s=avg(accepted,"final_window_s"),
                     no_open_work=sum(q["remaining"]==0 for q in accepted))


def return_legs(rows):
    from scripts.flexed_v8_integrated import root
    for row in rows:
        if row["group"]<74 or not row["received"]:
            continue
        ep=root(row["group"])/row["arm"]
        job=lines(ep/"private/robot/model_calls.jsonl")[-1]
        end=job["return_monotonic_seconds"]
        flight=lines(ep/"private/flight/flight.jsonl")
        after=[v for v in flight if v["event"]=="move_start" and v["t"]>=job["dispatched_monotonic_seconds"]
                 and (v["key"]=="H" or v["key"].startswith("home-leg-"))]
        if not after:
            continue
        first=after[0]["t"]-end
        if first<0:
            raise ValueError("Unverified early return")
        yield dict(group=row["group"],arm=row["arm"],open_work=row["remaining"],parts=len(after),
                   first_leg_after_s=first,final_leg_after_s=row["home_after_s"],
                   service_window_s=row["final_window_s"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("prefix",type=Path)
    a=p.parse_args()
    raw=lines(a.input)
    check=list(controls(raw))
    findings=list(compare(raw))
    samples=list(boundaries())
    print(digest(a.input),len(raw),len(check))
    print("different entry",sum(x["without_overrun"]>1 for x in check))
    for k,v in (("CHECK",check),("SUMMARY",findings),("INTERVAL",intervals(samples)),
               ("TERMINAL",return_legs(samples))):
        save(a.prefix,k,v)
    for x in findings:
        if x["weight"]=="design" and x["clock"]=="all" and not x["task"]:
            print(x["arm"],x["delivered"],round(x["total_s"],3),round(x["savings"],3),
                  x["actual_P"],x["adopted"],x["clipped"],x["sparse"],x["missing"])
