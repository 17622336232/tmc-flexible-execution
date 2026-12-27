"""Replay explicit preference combinations, separately from actual model responses.

The only change to the stored ordinary proposals is shown in 'variants'.
'old-et' applies both preferences to the historical controller; all other
variants enable entry choices. The controller never sees latencies or masks.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from statistics import mean
from itertools import product
import json

from scripts.flexed_v8_width_control import (GROUPS,SOURCES,study,entry,read,prior,BANK,PHASES,
                                             masks,archive,Calendar,replay,save_table)

VARIANTS={"old-et":("each","together",False),"et":("each","together",True),
          "ee":("each","each",True),"te":("together","each",True),"tt":("together","together",True)}
GEOMETRY={"active-"+k:v for k,v in VARIANTS.items() if not k.startswith("old-")}
COMPARISONS={**VARIANTS,**GEOMETRY}


def observed(log,model,*,allow_mixed=False):
    plan,=[e for e in log if e["event"]=="pair-delegation" and e["accepted"]]
    answers=[e for e in log if e["event"]=="receipt" and e["accepted"]]
    if (not plan["accepted"] or any(e["violations"] or e["conflict"] for e in answers)
            or sum(model.widths)!=len(model.final_exposures)):
        raise ValueError("A sensor question was not adopted")
    order=[k for k,p in model.asked]
    later=[k for k in order if k in plan["follow"]]
    groups=[]
    j=0
    for count in model.widths:
        group=order[j:j+count]
        j+=count
        if set(group)&set(later):
            if not set(group)<=set(later) and not allow_mixed:
                raise ValueError("Mixed and unpriced follow-up")
            groups.append(len(set(group)&set(later)))
    first=next(e for e in log if e["event"]=="relation-response" and e["status"]=="confirmed")
    early=[v for v in log if v["event"]=="advance-photo" and v["selected"].startswith("P")]
    adopted=[v for v in early if model.final_exposures.get(v["site"])==v["exposure"]]
    timely=[v for v in adopted if v["received"]<model.ends[v["step"]]]
    if (len(early)!=len({v["exposure"] for v in early})
            or any(model.env.frames[v["exposure"]]["received"]!=v["received"] or
                   model.accepted[v["site"]]<max(v["received"],model.ends[v["step"]]) for v in adopted)):
        raise ValueError("Premature or duplicate adoption")
    changed=[v for v in log if v.get("stage")=="released-order" and v.get("selected")=="reorder"]
    approach=[v for v in log if v["event"]=="advance" and v["selected"].startswith("P")]
    if any(not v["proof"]["ok"] or not v["reference"]["ok"] for v in changed):
        raise ValueError("Unreserved release")
    return dict(secondary=len(later),deferred=first.get("deferred_at_entry",False),
                approaches=tuple((v["step"],v["origin"],v["site"]) for v in approach),
                clocked_shutter_s=sum(v["received"]-model.env.frames[v["exposure"]]["camera_begin"]
                                      for v in timely),
                ordered_questions=" ".join(order),
                secondary_requests=len(groups),secondary_grouped=any(k>1 for k in groups),
                early_pictures=len(early),adopted_pictures=len(adopted),timely=len(timely),
                release_changes=len(changed),post_miss=sum(bool(v.get("retired")) for v in changed),
                post_hit=sum(bool(v.get("arrived")) for v in changed),
                post_group=sum(bool(v.get("question_order")) for v in changed),
                adopted=len(order),used_held=sum(v["event"]=="consumed-material" for v in log),
                wasted=sum(v["event"]=="unused-material" for v in log))


def evaluate(n,bits,profile,name,offer,h,clocks,*,extra=None,clock_class=None):
    settings={}
    if name in COMPARISONS:
        offer=deepcopy(offer)
        first,last,settings["width_preference"]=COMPARISONS[name]
        settings["release_geometry"]=name in GEOMETRY
        offer["work"].update(on_read=first,on_follow=last)
    else:
        settings["width_preference"]=True
    if extra:
        settings.update(extra)
    c=Calendar(clocks,study(n)["transfer"]["scene"])
    stamp={}
    def inspect(log,model):
        stamp.update(observed(log,model))
    kwargs={} if clock_class is None else {"clock_class":clock_class}
    r=replay(n,bits,profile,"frozen-flexed",offer,h,c,experiment=settings,watch=inspect,**kwargs)
    if name in ("et","tt","active-et","active-tt") and stamp["secondary"]>1 and not stamp["secondary_requests"]==1:
        raise ValueError("An explicit legal preference was silently ignored")
    return dict(group=n,mask="".join(str(int(b)) for b in bits),phase=profile,arm=name,
                missing_steps=c.stats["fallbacks"],sparse_steps=c.stats["sparse"],**r,**stamp)


def control():
    records=list(archive())
    for n,source in zip(GROUPS,SOURCES):
        h=prior(source,read(BANK))
        proposal=entry(n,"flexed",protocol=study)
        for bits,profile in product(masks(source),PHASES):
            for name in COMPARISONS:
                yield evaluate(n,bits,profile,name,proposal,h,records)
        print("closed",n,flush=True)


def summary(rows,arms=COMPARISONS):
    index={(r["group"],r["mask"],r["phase"],r["arm"]):r for r in rows}
    wanted={(n,"".join(str(int(b)) for b in bits),profile,a) for n,s in zip(GROUPS,SOURCES)
            for bits,profile,a in product(masks(s),PHASES,arms)}
    if len(rows)!=len(index) or set(index)!=wanted or any(not r["complete"] or not 2<=r["calls"]<=14
            or not 2<=r["adopted"]<=8 for r in rows):
        raise ValueError("Missing comparison, coverage or control")
    for n in (*GROUPS,"mandatory","all"):
        for a in arms:
            seq=[r for r in rows if (n=="all" or r["group"]==n or n=="mandatory" and r["group"]!=84)
                 and r["arm"]==a]
            def avg(key):
                return round(mean(x[key] for x in seq),6)
            time=lambda x:x["elapsed"]+.001*x["cpu_ms"]
            reference=a[7:] if a in GEOMETRY and a[7:] in arms else next(iter(arms))
            compare=lambda x:index[x["group"],x["mask"],x["phase"],reference]
            diffs=[compare(x)["elapsed"]-x["elapsed"] for x in seq]
            yield dict(group=n,arm=a,reference=reference,positions=len(seq),four=sum(r["first_width"]==4 for r in seq),
                       secondary_multi=sum(r["secondary_grouped"] for r in seq),
                       changed_at_entry=sum(r["deferred"] for r in seq),
                       elapsed_s=avg("elapsed"),with_cost_s=round(mean(time(x) for x in seq),6),
                       wait_s=avg("wait"),calls=avg("calls"),faster=sum(t>.0001 for t in diffs),
                       slower=sum(t<-.0001 for t in diffs),
                       worst_loss_s=round(max(0.,-min(diffs)),6),
                       remote_uses=sum(x["used_held"] for x in seq),discard_events=sum(x["wasted"] for x in seq),
                       early_pictures=sum(x["early_pictures"] for x in seq),
                       adopted_local=sum(x["adopted_pictures"] for x in seq),timely=sum(x["timely"] for x in seq),
                       release_changes=sum(x["release_changes"] for x in seq),
                       post_hit=sum(x["post_hit"] for x in seq),post_miss=sum(x["post_miss"] for x in seq),
                       post_group=sum(x["post_group"] for x in seq),
                       expired=sum(x["expired"] for x in seq),
                       missing_steps=sum(x["missing_steps"] for x in seq))


def compare_revisions(left,right):
    """Retain the failed intermediate version. Recount travel and service separately."""
    for records in (left,right):
        list(summary(records))
    initial={(v["group"],v["mask"],v["phase"],v["arm"]):v for v in left}
    for a in GEOMETRY:
        pairs=[(initial[x["group"],x["mask"],x["phase"],a],x) for x in right if x["arm"]==a]
        for label,j in (("extra-return-stress",0),("new-positions-only",1)):
            cases=[x[j] for x in pairs]
            base=[initial[v["group"],v["mask"],v["phase"],a[7:]] for v in cases]
            diffs=[x["elapsed"]-v["elapsed"] for x,v in zip(base,cases)]
            yield dict(version=label,arm=a,reference=a[7:],total=len(cases),
                mean_time_s=round(mean(v["elapsed"] for v in cases),6),
                net_s=round(mean(diffs),6),faster=sum(d>.0001 for d in diffs),
                slower=sum(d<-.0001 for d in diffs),worst_loss_s=round(max(0.,-min(diffs)),6),
                expirations=sum(x["expired"] for x in cases))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("table",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--previous",type=Path)
    p.add_argument("--change",type=Path)
    opt=p.parse_args()
    if not opt.read:
        with opt.raw.open("x",encoding="utf-8") as f:
            for r in control():
                print(json.dumps(r,allow_nan=False),file=f)
    with opt.raw.open(encoding="utf-8") as f:
        data=[json.loads(line) for line in f]
    results=list(summary(data))
    if opt.previous and opt.change:
        with opt.previous.open(encoding="utf-8") as f:
            save_table(opt.change,list(compare_revisions([json.loads(line) for line in f],data)))
    save_table(opt.table,results)
    print(results[-5:])
