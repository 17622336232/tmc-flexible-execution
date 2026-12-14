"""Post-seal time sensitivity. Never feed observed end times to a controller.

Price a shared service class at the same time for both arms. Body, actual
admissions, message count, setup and submitted evidence stay fixed. Only
the amount of overlap with each recorded service can change.
"""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path

from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_mobile_analysis import BASE,STANDARD,audit,clock_data
from scripts.flexed_v8_diagnostics import write


def profile(request,index):
    """Class at issue time. No classification using the future answer."""
    if index==1:
        return "entry"
    payload=request["input"]
    site=payload["geometry"]["station"]
    if site=="H":
        return "home"
    if site[:1] not in ("S","D"):
        raise ValueError("Unregistered pose")
    active=[k for k in ("pending_surveys","pending_details","pending_recheck","question_photos")
            if payload.get(k)]
    if len(active)>1:
        raise ValueError("Ambiguous reading class")
    width=len(payload[active[0]]) if active and active[0]!="pending_recheck" else 1
    if not 1<=width<=4:
        raise ValueError("Unregistered request width")
    return site[:1]+str(width)


def segment(issue,return_time,body,scale):
    if not isfinite(issue) or not isfinite(return_time) or issue>=return_time:
        raise ValueError("Invalid service clock")
    intervals=[(l-issue,u-issue) for l,u,*_ in body if l<return_time and u>issue]
    if any(l<0 or u<l for l,u in intervals) or any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])):
        raise ValueError("Cannot price a second operation on the same body")
    onset=intervals[0][0] if scale and intervals else 0.
    # TypeFly emits its first complete skill at an observed fraction of
    # its stream. Preserve the same fraction, then keep all physical gaps.
    return dict(speed=1.-onset/(return_time-issue),
                intervals=[(l-onset,u-onset) for l,u in intervals])


def blocked(seg,t):
    if t<0 or not isfinite(t):
        raise ValueError("Invalid service duration")
    return t-sum(max(0.,min(t*seg["speed"],r)-l) for l,r in seg["intervals"])


def sample(folder,cfg):
    row=audit(folder,cfg)
    item=dict(name=folder.name,passed=row["passed"],original=row["elapsed_s"],
        accounted=row["restricted_s"],observed_wait=row["wait_s"],seal=digest(folder/"digests.json"))
    if not row["passed"]:
        return dict(item,failed=row["errors"])
    questions=lines(folder/"private/robot/model_calls.jsonl")
    jobs,body,open_action=clock_data(folder)
    if open_action or len(jobs)!=len(questions):
        raise ValueError("Unclosed action or service")
    from scripts.flexed_v8_mobile_prior import settled_turn
    rec={r["call"]:r for r in lines(folder/"private/robot/scheduler.jsonl") if r["event"]=="receipt"}
    costs=[]
    for a,b,_,i in jobs:
        kind=profile(questions[i-1],i)
        x=segment(a,b,body,folder.name=="typefly")
        attachments=questions[i-1]["image_sha256"]
        if (not isinstance(attachments,list) or
                any(not isinstance(t,str) or len(t)!=64 for t in attachments)):
            raise ValueError("Missing original image manifest")
        follow=bool(i>1 and settled_turn(questions[i-1]["input"],questions[i-2],rec.get(i-1)))
        costs.append(dict(x,role=kind,time=b-a,attachments=len(attachments),continuation=follow))
    observed=sum(blocked(x,x["time"]) for x in costs)
    if abs(observed-row["wait_s"])>1.e-5:
        raise ValueError("Failed to reproduce actual blocking time")
    gross=row["elapsed_s"]-observed
    if gross<=0 or any(abs(gross+sum(blocked(x,t) for x in costs)-row[k])>1.e-5
            for t,k in zip(STANDARD,("fixed_3_5s","fixed_6s","fixed_9s"))):
        raise ValueError("The original equal-service controls do not agree")
    return dict(item,fixed=gross,costs=costs,
                outside_scenario=sum(not STANDARD[0]<=x["time"]<=STANDARD[-1] for x in costs))


def labels(word,scheme):
    if scheme=="one":
        return "all"
    if scheme=="stage":
        return word if word in ("entry","home") else word[0]
    if scheme=="stage-width":
        return word
    raise ValueError("Unknown sharing rule")


def cells(test,ref,scheme,low,high):
    """All changes of slope, including action onset AND completion."""
    if not 0<low<=high or not isfinite(high):
        raise ValueError("Positive finite range required")
    groups={}
    for arm,run in enumerate((test,ref)):
        for q in run["costs"]:
            # The requested field count and actual image count differ.
            # A history view or a departure photo may add an attachment.
            if scheme in ("stage-width-images","stage-width-images-intent"):
                if type(q.get("attachments")) is not int or q["attachments"]<0:
                    raise ValueError("Unverified attachment count")
                key=q["role"]+"-i"+str(q["attachments"])
                if scheme=="stage-width-images-intent" and q["continuation"]:
                    key+="-post-record"
            else:
                key=labels(q["role"],scheme)
            groups.setdefault(key,([],[]))[arm].append(q)
    result={}
    for key,(ours,theirs) in groups.items():
        knots={low,high}
        for q in ours+theirs:
            for bounds in q["intervals"]:
                for coordinate in bounds:
                    v=coordinate/q["speed"]
                    if low<v<high:
                        knots.add(v)
        result[key]=[(t,sum(blocked(q,t) for q in ours),sum(blocked(q,t) for q in theirs))
                     for t in sorted(knots)]
    return result


def compare(test,ref,scheme,low=STANDARD[0],high=STANDARD[-1]):
    """A positive time ratio has its extrema at vertices of each linear piece.

    At a fixed test/reference ratio, the linear difference separates by
    request class. Update the ratio using the extremal witness and check
    convergence against its exact reduced cost.
    """
    if not test["passed"] or not ref["passed"]:
        return dict(available=False,reason="failed position retained",
                    difference_in_restricted_seconds=ref["accounted"]-test["accounted"])
    pieces=cells(test,ref,scheme,low,high)
    def extreme(which):
        r=1.
        for _ in range(64):
            v={key:which(group,key=lambda p:p[1]-r*p[2]) for key,group in pieces.items()}
            f=test["fixed"]+sum(z[1] for z in v.values())
            b=ref["fixed"]+sum(z[2] for z in v.values())
            if abs(f-r*b)<1e-9:
                return dict(fraction=1.-f/b,test=f,reference=b,scenario={k:p[0] for k,p in v.items()})
            r=f/b
        raise ValueError("Did not verify the extremal witness")
    return dict(available=True,observed=1.-test["original"]/ref["original"],
                scheme=scheme,least=extreme(max),most=extreme(min),
                grid={k:len(v) for k,v in pieces.items()})


def study(folder):
    reg=folder/"registration.json"
    cfg=read(reg)["config"]
    if any(not (folder/k/"digests.json").exists() for k in cfg["order"]):
        raise ValueError("No partial comparisons")
    entries={k:sample(folder/k,cfg) for k in cfg["order"]}
    contrasts={}
    for candidate in ("flexed","common"):
        if candidate not in entries:
            continue
        for k,v in entries.items():
            if k==candidate or candidate=="common" and k!="original":
                continue
            contrasts[candidate+"-to-"+k]={label:compare(entries[candidate],v,label)
                                            for label in ("one","stage","stage-width","stage-width-images","stage-width-images-intent")}
    return dict(group=cfg["id"],range=[STANDARD[0],STANDARD[-1]],arms=entries,contrasts=contrasts,
        registration=digest(reg),program=digest(Path(__file__)),
        scope="Conditional on unchanged physical moves, authorization, photographs, subsequent responses "
              "and delivery status. Not a counterfactual execution, forecast or confidence interval. "
              "One clock per class, independently variable over the original registered sensitivity range.")


def cohort(runs,method,*,conditional=False):
    """Independent shared service clocks within each matching layout.

    Failed arms pay exactly their registered cost. Only a pair in which
    both arms were registered can enter. Set conditional to report results
    restricted to common passes separately. A no-service failure has no
    clock knots; it still contributes all of its cap to the denominator.
    """
    pairs=[(name,arms["flexed"],arms[method]) for name,arms in runs.items()
           if "flexed" in arms and method in arms]
    unfiltered=len(pairs)
    if conditional:
        pairs=[p for p in pairs if p[1]["passed"] and p[2]["passed"]]
    if not pairs:
        return dict(matched=unfiltered,used=0,conditional=conditional)
    def gather(column):
        complete=0
        capped=original=fixed=0.
        costs=[]
        outside=0
        for item in pairs:
            group=item[0]
            k=item[column]
            original+=k["accounted"]
            if not k["passed"]:
                capped+=k["accounted"]
                continue
            complete+=1
            outside+=k["outside_scenario"]
            fixed+=k["fixed"]
            for req in k["costs"]:
                # One stratum per layout, role, width, attachments and
                # prior record completion. No test-side prompts required.
                costs.append(dict(req,role=group+"/"+req["role"]))
        return dict(passed=True,original=original,fixed=fixed+capped,
                    costs=costs,capped=capped,complete=complete,outside=outside)
    left,right=gather(1),gather(2)
    estimate=compare(left,right,"stage-width-images-intent")
    def summary(k):
        return dict(complete=k["complete"],capped_s=k["capped"],mean_s=k["original"]/len(pairs),
                    outside=k["outside"],calls_on_completed=len(k["costs"]))
    changes=[z[2]["accounted"]-z[1]["accounted"] for z in pairs]
    return dict(matched=unfiltered,used=len(pairs),groups=[v[0] for v in pairs],conditional=conditional,
                flexed=summary(left),reference=summary(right),saved_ratio=estimate["observed"],
                least=estimate["least"]["fraction"],most=estimate["most"]["fraction"],
                observed_s=sum(changes),timing_only_s=sum(x for x,z in zip(changes,pairs)
                               if z[1]["passed"] and z[2]["passed"]))


def series(last):
    """Two version boundaries chosen by the implementation history."""
    if not 15<=last<100:
        raise ValueError("Must include the beginning of variable grouping")
    runs={}
    ledgers={}
    for n in range(4,last+1):
        p=BASE/("row-dev%02d"%n)
        reg=p/"registration.json"
        cfg=read(reg)["config"]
        if (cfg["id"]!=p.name or cfg["study"]!="development" or cfg["count"]!=6
               or cfg.get("calibration_cracks") is not None or cfg["model"]!="gpt-6.1-terra"
               or cfg["effort"]!="medium" or any(not (p/k/"digests.json").exists() for k in cfg["order"])):
            raise ValueError("Unsettled or unmatched development cohort")
        ledgers[p.name]=dict(registration=digest(reg),seals={k:digest(p/k/"digests.json") for k in cfg["order"]})
        runs[p.name]={k:sample(p/k,cfg) for k in cfg["order"]}
    panels={}
    for first in (4,15):
        window={k:v for k,v in runs.items() if int(k[-2:])>=first}
        panels[str(first)]={m:[cohort(window,m,conditional=c) for c in (False,True)]
               for m in ("original","common","typefly","srdrone","prefetch","without-history","early-group")}
    return dict(through=last,ledger=ledgers,program=digest(Path(__file__)),windows=panels,
            scope="Post-hoc sensitivity per aligned development layout. Failures keep their cap. "
             "Original observations outside the common range are counted. Fixed answers and actions, "
             "no confidence intervals, unseen trials or claim of causal attribution.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("group",nargs="?")
    p.add_argument("--series-through",type=int)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.series_through is not None:
        if args.group:
            p.error("Choose only one scope")
        result=series(args.series_through)
        write(args.out,result)
        for cut,methods in result["windows"].items():
            for m,(a,b) in methods.items():
                print(cut,m,a["used"],b["used"],[[round(100*v[z],2) for z in
                     ("saved_ratio","least","most")] for v in (a,b) if v["used"]])
        raise SystemExit
    if not args.group:
        p.error("Choose a group or a series")
    result=study(BASE/args.group)
    write(args.out,result)
    for key,row in result["contrasts"].items():
        print(key,[(name,round(v["least"]["fraction"]*100,2),round(v["most"]["fraction"]*100,2))
                   if v["available"] else (name,"unavailable") for name,v in row.items()])
