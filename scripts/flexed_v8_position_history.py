"""Restore the station order omitted from the old aggregate. No evaluator data."""
from collections import Counter
from functools import lru_cache
from scripts.flexed_v8_stage_bank import (ARM,HISTORY,TEMPLATES,controls,trial,instruction,
                root,layout_checks,read,sequences,assemble)
from scripts.flexed_v8_choice_history import snapshots


@lru_cache(None)
def restore():
    _,bank=next(iter(snapshots()))
    original={v["block"]:v for v in bank["series"]}
    signatures={}
    for _,n in TEMPLATES:
        camera=controls(trial(n))["inspection"]
        if not getattr(camera,"single_target",False):
            signatures[instruction(camera)]=camera.name("S1")
    result=[]
    for i,n in enumerate(HISTORY):
        site=root(n)
        layout_checks(site,read(site/"registration.json")["config"])
        block="past-%03d"%i
        raw=[sequences(site,m,signatures) for m in ARM]
        if assemble(raw,block)!=original.get(block):
            raise ValueError("This is not the original historical camera panel")
        if block not in original:
            continue
        for seq in raw:
            record=assemble([seq],block)
            if not record or not record["each"]:
                continue
            observation,=record["each"]
            series=observation["observations"]
            views=tuple(x["views"][0] for x in seq[:len(series)])
            if len(set(views))!=len(series) or observation not in original[block]["each"]:
                raise ValueError("Unmatched or repeated instrument visit")
            # No scene IDs or method labels are needed at run time.
            result.append(dict(block=block,field=record["field"],views=views,
                               trace=observation,conflict=original[block]["disagreement"]))
    return tuple(result)


def audit():
    for field in ("blocked","reading","cracked","box_count"):
        data=[x for x in restore() if x["field"]==field and x["trace"]["scope"]=="instrument"]
        grouped=Counter()
        for item in data:
            trace=item["trace"]["observations"]
            if any(c["scope"]!="instrument" for c in trace):
                continue
            status="".join(str(int(q["outcome"][0])) if q["status"]=="complete" else "?"
                           for q in trace)
            grouped[item["block"]," ".join(item["views"]),status]+=1
        for (block,views,status),count in sorted(grouped.items()):
            yield dict(field=field,block=block,order=views,observed=status,count=count)


if __name__=="__main__":
    for v in audit():
        if v["field"] in ("blocked","reading"):
            print(v["field"],v["block"],v["order"],v["observed"],v["count"])
