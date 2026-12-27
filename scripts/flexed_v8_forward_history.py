"""Make a prospective, time-bounded first-width query from an immutable prefix.

No subsequent mission is run here. Queries may use earlier ordinary assignments
to define a shape, never to claim that an earlier choice or score was improved.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import islice
from pathlib import Path

from scripts.flexed_v8_stream_sources import (ORDER,contexts,bind,mark,save,read,root,
                                            FULL,snapshots,canonical)
from scripts.flexed_v8_notice_history import changes,replacements,study,price
from scripts.flexed_v8_recovered_clocks import recover
from scripts.flexed_v8_duty_effect import support,filled,GROUPS
from scripts.flexed_v8_stream_missions import FLAGS
from research.flexed_v8.panel_timing import typed


def shape(spec):
    """Public action and condition class, without seed, identity, label or price."""
    return canonical({k:spec.get(k) for k in ("scene","family","mode","first","second",
                   "scope","properties","condition","survey","detail")})


def index(label):
    if not label.startswith("past-") or not label[5:].isdigit():
        raise ValueError("Unknown observation block")
    i=int(label[5:])
    if not 0<=i<len(FULL):
        raise ValueError("Unregistered historical layout")
    return FULL[i]


@lru_cache(None)
def historical_shape(n):
    return shape(read(root(n)/"registration.json")["config"]["transfer"])


def frozen(cut):
    if cut not in (80,87):
        raise ValueError("Undeclared temporal cutoff")
    pos=1 if cut==80 else 2
    stage,original=next(islice(snapshots(),pos,pos+1))
    if stage!=("before-second" if cut==80 else "before-new"):
        raise ValueError("Incorrect historical prefix")
    flags,listing=contexts(original,authorized=[n for n in FULL if n<=cut])
    updates,_=replacements(original)
    revised,log=recover(changes(original,updates,"checked"))
    after=support(revised)
    flags=bind(original,after,flags)
    limited=mark(after["series"],flags)
    if any(index(v["block"])>cut for v in limited):
        raise ValueError("New role entered an earlier bank")
    return dict(after,first_streams=dict(order=ORDER,series=limited)),listing,log


def restrict(bank,template=None,omit=None):
    """Only the declared role stress narrows the width reference.

    Omitting a complete layout removes its entire recorded camera program
    from this development bank, not just an unfavorable or missing result.
    """
    items=bank["series"]
    pair=bank["first_streams"]
    comparable=pair["series"]
    if omit is not None and omit not in {v["block"] for v in items}:
        raise ValueError("No such historical layout")
    if [v["block"] for v in items]!=[v["block"] for v in comparable]:
        raise ValueError("Misaligned panels")
    full=[v for v in items if v["block"]!=omit]
    exact=[v for v in comparable if v["block"]!=omit and
           (template is None or historical_shape(index(v["block"]))==template)]
    return dict(bank,series=full,first_streams=dict(pair,series=exact))


def quote(n,cut,bank,times,level,omit):
    sensor={}
    def inspect(v,args):
        p,_,schema,c,*_=args
        q=c.prior["first_streams"]["series"]
        role=schema.name(p.order[0])
        if (q!=bank["first_streams"]["series"] or any(index(x["block"])>cut for x in q)
                or any(v["block"]==omit for v in c.prior["stage_series"])):
            raise ValueError("Changed the price bank")
        records=[x for x in q if x["field"]==role]
        sensor.update(field=role,related=len(records),single_layouts=sum(any(typed(y) and
           y["status"]=="complete" for y in x["each"]) for x in records),
           multi_layouts=sum(any(typed(y) and y["status"]=="complete" for y in x["together"])
                            for x in records),
           cpu_ms=1000*v.get("compute_s",0.),risk=v.get("scores",{}).get("together",{}).get("risk_delta"),
           adverse=v.get("scores",{}).get("together",{}).get("worst_gain_group"))
    try:
        result=price(n,bank,times,flags=FLAGS,inspect=inspect)
    except ValueError as exc:
        if str(exc)!="Budget clipped before any observation":
            raise
        result=dict(width=1,estimated_gain=None,paired=None,why="calculation-limit",
                    unverified=None,checks=False)
    if result["width"]==4 and not result["checks"]:
        raise ValueError("Adoption without joint resource check")
    stats=dict(field="",related=0,single_layouts=0,multi_layouts=0,cpu_ms=None,risk=None,adverse=None)
    stats.update(sensor)
    return dict(cutoff=cut,template=n,scope=level,omitted=index(omit) if omit else None,
                **result,**stats)


def probe(cut,times):
    bank,_,_=frozen(cut)
    for n in GROUPS:
        shape_id=shape(study(n)["transfer"])
        for level,wanted in (("camera",None),("condition",shape_id)):
            current=restrict(bank,wanted)
            first=quote(n,cut,current,times,level,None)
            yield first
            if first["why"] in ("unchanged-primary-order","calculation-limit"):
                continue
            for x in current["first_streams"]["series"]:
                if x["field"]==first["field"]:
                    key=x["block"]
                    yield quote(n,cut,restrict(bank,wanted,key),times,level,key)


def summarize(rows):
    for d in rows:
        if d["omitted"] is not None:
            continue
        related=[r for r in rows if r["omitted"] is not None and
                 (r["cutoff"],r["template"],r["scope"])==(d["cutoff"],d["template"],d["scope"])]
        losses=[r for r in related if d["width"]!=r["width"]]
        yield dict(d,exclusions=len(related),decisions_changed=len(losses),
                   fewer_than_four=sum(r["why"]=="insufficient-matched-layouts" for r in losses),
                   switched_without_clip=" ".join(str(q["omitted"]) for q in losses
                                  if q["why"]!="calculation-limit"),
                   clipped=sum(v["why"]=="calculation-limit" for v in [d]+related))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("prefix",type=Path)
    args=parser.parse_args()
    times=filled()[1]
    table=[d for cutoff in (80,87) for d in probe(cutoff,times)]
    result=list(summarize(table))
    save(args.prefix,"PRICES",table)
    save(args.prefix,"DECISIONS",result)
    print(len(table),Counter(v["why"] for v in table))
    for d in result:
        if d["cutoff"]==87:
            print(d["template"],d["scope"],d["width"],d["why"],d["paired"],
                  d["decisions_changed"],d["switched_without_clip"])
