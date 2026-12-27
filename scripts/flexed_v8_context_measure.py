"""Chronological test of release- and recency-conditioned measurement costs."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean
from research.flexed_v8.release_context import MODELS,measure,comparisons
from research.flexed_v8.inspection import Inspection
from research.flexed_v8.conditional_material import LocalCamera
from research.flexed_v8.dual_sensor import TwoViews
from scripts.flexed_v8_choice_history import HISTORY,SOURCES,GROUPS,old,study,read,snapshots,save_table
from scripts.flexed_v8_stage_bank import root
from scripts.flexed_v8_window_clocks import platform

POSITIONS=HISTORY+SOURCES+GROUPS


def context(i):
    if i in HISTORY:
        cfg=read(root(i)/"registration.json")["config"]
    else:
        cfg=(old if i in SOURCES else study)(i)
    spec=cfg["transfer"]
    if spec.get("mode")=="paired":
        sensor=TwoViews.public(spec,cfg["instruction"])
    elif cfg.get("local_photography"):
        sensor=LocalCamera.load(spec)
    else:
        sensor=Inspection.load(spec)
    return sensor,spec["scene"]


def legs(clocks,scene):
    def span(a,b):
        x,=[v for v in clocks if v["scene"]==scene and v["source"]==a and v["target"]==b]
        if x["layouts"]<4 or x["indirect"]:
            raise ValueError("Only measured adjacent legs")
        return x["median_s"]
    return tuple(span(a,b)+span(b,b) for a,b in zip(("S1","S2","S3"),("S2","S3","S4")))


def records():
    values=list(snapshots())
    for (_,a),(_,b) in zip(values,values[1:]):
        if a["series"]!=b["series"][:len(a["series"])]:
            raise ValueError("A future update revised the past")
    clock=platform()
    seen=set()
    for r in values[-1][1]["series"]:
        i=int(r["block"][5:])
        if i in seen or i<0 or r["block"]!="past-%03d"%i:
            raise ValueError("Unknown or duplicate layout")
        seen.add(i)
        n=POSITIONS[i]
        sensor,scene=context(n)
        yield from measure(n,sensor,r,legs(clock,scene))


def split(data):
    for period,orders in (("first",SOURCES),("second",GROUPS)):
        earlier=[x for x in data if x.position<min(orders)]
        targets=[x for x in data if x.position in orders]
        if {x.position for x in targets}!={i for i in orders if not getattr(context(i)[0],"single_target",False)}:
            raise ValueError("Missing release class in the assessment")
        for row in comparisons(earlier,targets):
            yield dict(period=period,**row)


def inventory(data):
    for label,cut in (("archive",min(SOURCES)),("first",min(GROUPS)),("second",max(GROUPS)+1)):
        sets=defaultdict(list)
        for s in data:
            if s.position<cut:
                sets[s.field,s.release].append(s)
        for (field,release),xs in sorted(sets.items()):
            each={v.position:v for v in xs if v.kind=="each"}
            joined={v.position:v for v in xs if v.kind=="together"}
            common=each.keys()&joined.keys()
            complete=sum(bool(each[k].wall and joined[k].wall) for k in common)
            for kind,side in (("each",each),("together",joined)):
                valid=[v for v in side.values() if v.wall]
                def time(key):
                    return mean(v.time(key) for v in valid) if valid else None
                yield dict(up_to=label,field=field,release=release,kind=kind,
                        blocks=len(side),samples=sum(v.samples for v in side.values()),
                        refused=sum(v.refused for v in side.values()),valid_blocks=len(valid),
                        pairs=len(common),valid_pairs=complete,wall=time("wall"),visible=time("visible"))


def summary(rows):
    for label in ("first","second","all"):
        for model in MODELS:
            subset=[r for r in rows if r["model"]==model and (label=="all" or label==r["period"])]
            for metric in ("risk","wall","visible"):
                def avg(rs):
                    return mean(v["loss_"+metric] for v in rs) if rs else None
                supported=[r for r in subset if r["loss_"+metric] is not None]
                shared=[r for r in supported if r["shared_"+metric]]
                yield dict(period=label,model=model,metric=metric,total=len(subset),
                           observed=sum(r["observed_"+metric] is not None for r in subset),
                           support=len(supported),average=avg(supported),intersection=len(shared),
                           matched=avg(shared))


def save(prefix,name,rows):
    """Write once; independent --read invocations verify the archived bytes."""
    from tempfile import TemporaryDirectory
    def clean(v):
        return round(v,6) if isinstance(v,float) else v
    target=Path(str(prefix)+"_"+name+".csv")
    data=[{k:clean(v) for k,v in r.items()} for r in rows]
    if not target.exists():
        return save_table(target,data)
    with TemporaryDirectory() as root:
        check=Path(root)/"table.csv"
        save_table(check,data)
        if check.read_bytes()!=target.read_bytes():
            raise ValueError("Table changed. Preserve the original and use a new label: "+target.name)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    a=p.parse_args()
    data=list(records())
    rows=list(split(data))
    scores=list(summary(rows))
    save(a.prefix,"SUPPORT",inventory(data))
    save(a.prefix,"SCORES",scores)
    save(a.prefix,"PREDICTIONS",rows)
    for v in scores:
        if v["period"]=="all":
            print(v)
