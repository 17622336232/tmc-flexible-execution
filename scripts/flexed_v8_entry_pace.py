"""Can the already returned plan predict a later camera service?

Only chronological historical prefixes. No planner, current answer, grader,
or credential is an input to predict(). The independent flight calendar
maps the target and its predictions to a common foreground-cost estimand.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import median, mean

from research.flexed_v8.panel_timing import service_span
from scripts.flexed_v8_context_measure import legs,save
from scripts.flexed_v8_stage_bank import digest,read,lines,root,sequences,assemble,layout_checks,ARM
from scripts.flexed_v8_stream_sources import FULL,inputs,signatures
from scripts.flexed_v8_window_clocks import platform

REGISTRATION="0ef039abc9da12295827dbb8861c222cd54ea39b4ef7af27a67950b91b125281"
SIGNALS=("archive","tls","submitted","total")
VALUES=("write_s","duration")
METRICS=VALUES+("foreground",)


@dataclass(frozen=True)
class Context:
    number: int
    method: str
    role: str
    width: int
    opening: tuple
    start: float
    end: float
    scene: str


@dataclass(frozen=True)
class Series:
    context: Context
    released: tuple  # (write time, entire service) for each accepted comparable position


def opening(record):
    span=record["return_monotonic_seconds"]-record["dispatched_monotonic_seconds"]
    clock=record.get("connection_phase_seconds",{})
    if not record.get("output") or record.get("error"):
        return ()
    x=(0.,clock["tls"],clock["submitted"],span)
    if not (all(map(isfinite,x)) and 0<=x[1]<=x[2]<span):
        raise ValueError("Non-causal plan time")
    return x


def clocks(folder):
    src=folder/"private/robot"
    jobs=lines(src/"model_calls.jsonl")
    events=lines(src/"sends.jsonl")
    if len(jobs)!=len(events) or not events:
        raise ValueError("Missing reservations")
    seen=0
    for j,(item,notice) in enumerate(zip(jobs,events),1):
        begin=item["dispatched_monotonic_seconds"]
        end=item["return_monotonic_seconds"]
        if (not seen<=begin<end or not isfinite(end) or not isfinite(notice["wall"])
                or notice["reservation"]!=j or notice["image_sha256"]!=item["image_sha256"]
                or item["model"]!="gpt-6.1-terra" or item["reasoning_effort"]!="medium"):
            raise ValueError("Unmatched historical clock")
        seen=end
    path=folder/"result.json"
    if read(folder/"digests.json")["result.json"]!=digest(path):
        raise ValueError("Changed closure")
    summary=read(path)
    closed=summary["started"]+summary["elapsed"]
    if not seen<=closed or not isfinite(closed):
        raise ValueError("Open trial")
    start=events[0]["wall"]
    return jobs,start,start+(closed-jobs[0]["dispatched_monotonic_seconds"])


def prefix(valid,series):
    result=[]
    for x in series[:valid]:
        if x["scope"]!="instrument" or x["status"]!="complete" or x["write_s"] is None:
            break
        if not 0<=x["write_s"]<=x["duration"] or not isfinite(x["duration"]):
            raise ValueError("Invalid service time")
        result.append((x["write_s"],x["duration"]))
    return tuple(result)


def collect(layouts=FULL):
    if not layouts or tuple(layouts)!=FULL[:len(layouts)]:
        raise ValueError("Only a registered history prefix")
    sig=signatures()
    audit=[]
    data=[]
    for n in layouts:
        directory=root(n)
        cfg=read(directory/"registration.json")["config"]
        layout_checks(directory,cfg)
        windows={m:clocks(directory/m) for m in ARM}
        t0=min(v[1] for v in windows.values())
        t1=max(v[2] for v in windows.values())
        for arm,(jobs,_,_) in windows.items():
            signal=opening(jobs[0])
            if jobs[0]["input"].get("question_photos"):
                raise ValueError("Opening is a measurement")
            asked=sum(bool(j["input"].get("question_photos")) for j in jobs[1:])
            series=sequences(directory,arm,sig)
            candidate=assemble([series],"paired")
            role=status="none"
            reason=("no-plan" if not signal else "no-sensor" if not asked else
                    "different-service" if not series else "different-entry")
            count=width=usable=matched=0
            if candidate:
                if not signal:
                    raise ValueError("Measurements on a missing plan")
                role=candidate["field"]
                piece,=candidate["each"]+candidate["together"]
                status=piece["status"]
                ctx=inputs(directory,arm,series,piece,sig)
                count=ctx.size
                matched=ctx.valid
                width=len(series[0]["views"])
                ok=prefix(matched,series)
                usable=len(ok)
                reason=ctx.reason
                if usable<matched:
                    x=series[usable]
                    reason=("controller" if x["scope"]!="instrument" else
                            x["status"] if x["status"]!="complete" else "no-write")
                if ok:
                    key=Context(n,arm,role,width,signal,t0,t1,cfg["transfer"]["scene"])
                    data.append(Series(key,ok))
            audit.append(dict(layout=n,method=arm,plan=bool(signal),calls=len(jobs),
                sensors=asked,front=len(series),role=role,width=width,issued=count,matched=matched,
                usable=usable,status=status,reason=reason))
    return data,audit


def eligible(history,target,index):
    groups=defaultdict(list)
    for row in history:
        x=row.context
        if (x.number!=target.number and x.end<target.start and
              (x.role,x.width)==(target.role,target.width) and len(row.released)>index):
            groups[x.number].append((x.opening,row.released[index]))
    return groups


def predict(past,signal):
    if len(past)<4:
        return {}
    estimates={}
    for k,name in enumerate(SIGNALS):
        def adjusted(i):
            return signal[k]+median(median(y[i]-x[k] for x,y in rows) for rows in past.values())
        w,t=adjusted(0),adjusted(1)
        estimates[name]=(max(w,0.),max(t,w,0.),bool(min(w,t-w)<0))
    return estimates


def evaluate(data,calendar):
    for row in sorted(data,key=lambda s:s.context.start):
        c=row.context
        support=[]
        predictions=[]
        base=dict(layout=c.number,method=c.method,role=c.role,width=c.width)
        def output(metric,step,observed,scores,clips):
            return dict(**base,metric=metric,step=step,support=min(support) if step==0 else support[-1],
                        observed=observed,**scores,**{k+"_clipped":v for k,v in clips.items()})
        for i,y in enumerate(row.released):
            training=eligible(data,c,i)
            pred=predict(training,c.opening)
            predictions.append(pred)
            support.append(len(training))
            if pred:
                for j,key in enumerate(VALUES):
                    yield output(key,i+1,y[j],{s:p[j] for s,p in pred.items()},
                                {s:int(p[2]) for s,p in pred.items()})
        if len(predictions)*c.width!=4 or not all(predictions):
            continue
        action=calendar[c.scene] if c.width==1 else ()
        def foreground(pairs):
            return service_span(dict(write_s=[x[0] for x in pairs],
                                     duration=[x[1] for x in pairs]),action)
        yield output("foreground",0,foreground(row.released),
                {k:foreground([x[k] for x in predictions]) for k in SIGNALS},
                {k:sum(x[k][2] for x in predictions) for k in SIGNALS})


def group_mean(rows,fn):
    """Equal layouts, equal contributing controllers within one layout."""
    values=defaultdict(lambda: defaultdict(list))
    for r in rows:
        values[r["layout"]][r["method"]].append(fn(r))
    return mean(mean(mean(a) for a in b.values()) for b in values.values())


def report(rows):
    groups=defaultdict(list)
    for r in rows:
        for period in ("all","later" if 74<=r["layout"]<=87 else "earlier"):
            for role,width in (("all",0),("all",r["width"]),(r["role"],r["width"])):
                groups[period,role,width,r["metric"]].append(r)
    for (period,role,width,metric),positions in sorted(groups.items()):
        by=lambda fn:group_mean(positions,fn)
        errors={k:by(lambda r:abs(r[k]-r["observed"])) for k in SIGNALS}
        yield dict(period=period,role=role,width=width,metric=metric,
                   layouts=len({r["layout"] for r in positions}),positions=len(positions),
                   least=min(r["support"] for r in positions),most=max(r["support"] for r in positions),
                   actual=by(lambda r:r["observed"]),**errors,
                   tls_improvement=errors["archive"]-errors["tls"],
                   **{k+"_clipped":sum(v[k+"_clipped"] for v in positions) for k in SIGNALS})


def run(path):
    if digest(Path("docs/FLEXED_V8_ENTRY_PACE_PROTOCOL.md"))!=REGISTRATION:
        raise ValueError("Changed study")
    data,audit=collect()
    scales=platform()
    calendar={s:legs(scales,s) for s in {r.context.scene for r in data}}
    rows=list(evaluate(data,calendar))
    scores=list(report(rows))
    print(len(audit),sum(r["calls"] for r in audit),Counter(r["reason"] for r in audit))
    print(len(data),sum(len(v.released) for v in data),len(rows))
    for x in scores:
        if x["role"]=="all" and not x["width"]:
            print(x["period"],x["metric"],x["layouts"],x["positions"],
                *(round(x[q],4) for q in SIGNALS))
    if path:
        path.parent.mkdir(parents=True,exist_ok=True)
        save(path,"CENSUS",audit)
        save(path,"POSITIONS",rows)
        save(path,"MODEL",scores)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--prefix",type=Path)
    run(p.parse_args().prefix)
