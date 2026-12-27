"""Pre-observation width decisions under a measured opening connection."""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from functools import lru_cache
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

from research.flexed_v8.connection import tag,History,SimulatedOpening
from scripts.flexed_v8_entry_pace import collect,read,root,opening,FULL,digest
from scripts.flexed_v8_branch_trials import FIRST,filled,price,frozen,GROUPS,save
from scripts.flexed_v8_live_slots import controls,study,Camera
from scripts.flexed_v8_forward_history import index

LOCK="32afb56d0ff9082e7d74b76efeab8c41f6691c7135c732d16c83652cfa23c166"
ACTIVE=dict(FIRST,matched_direct_prefix=True)


def current(n):
    home=root(n)/"flexed"
    name="private/robot/model_calls.jsonl"
    if read(home/"digests.json")[name]!=digest(home/name):
        raise ValueError("Changed first-return evidence")
    with (home/name).open() as f:
        job=json.loads(f.readline())
    if (job["input"]["authorized_task"]!=study(n)["instruction"] or
        job["input"].get("records") or job["input"].get("question_photos") or
        job["input"]["geometry"]["station"]!="H"):
        raise ValueError("Different opening")
    return opening(job)[1]


@lru_cache(None)
def trained(cut):
    bank,_,_=frozen(cut)
    data,_=collect(tuple(i for i in FULL if i<=cut))
    if cut==80:
        from scripts.flexed_v8_custody_prior import first_send
        if max(s.context.end for s in data)>=min(first_send(n) for n in GROUPS):
            raise ValueError("Overlapping history")
    if digest(Path("docs/FLEXED_V8_CONNECTED_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed test")
    samples=defaultdict(lambda:defaultdict(list))
    for row in data:
        role=row.context.role
        samples[role][row.context.number].append(row.context.opening[1])
    support={}
    controls={}
    for role,units in samples.items():
        values=[v for group in units.values() for v in group]
        support[role]=(min(values),max(values),len(units))
        controls[role]={n:median(seq) for n,seq in units.items()}
    sources={}
    target=bank["first_streams"]
    for panel in target["series"]:
        for which,width in (("each",1),("together",4)):
            for sample in panel[which]:
                if sample["status"]!="complete" or sample["scope"]!="instrument":
                    continue
                key=tag(panel["block"],which,sample)
                eligible=[r.context for r in data if r.context.number==index(panel["block"])
                    and r.context.role==panel["field"] and r.context.width==width
                    and len(r.released)*width==4 and
                    tuple(zip(sample["write_s"],sample["duration"]))==r.released]
                if len(eligible)>1 or key in sources:
                    raise ValueError("Ambiguous plan timing")
                if eligible:
                    sources[key]=eligible[0].opening[1]
    return dict(bank,first_streams=dict(target,network=History(support,sources))),controls


def contrast(n,bank,times,value=None):
    flags=dict(ACTIVE,connection_history=value is not None)
    info={}
    def capture(q,args):
        p,frame,spec,costs,opts,scope=args
        if value is not None and getattr(costs,"opening_tls",None)!=value:
            raise ValueError("Plan signal did not reach the first decision")
        row=q.get("connection",{})
        info.update(condition=row.get("reason","unused"),single=row.get("each"),
           group=row.get("together"),kept=row.get("retained"),overhead_ms=1000*q["compute_s"])
    with patch.object(Camera,"simulated_opening",SimulatedOpening(value),create=True):
        choice=price(n,bank,times,flags=flags,inspect=capture)
    if choice["width"]>1 and not choice["checks"]:
        raise ValueError("Unproven alternative")
    return dict(**choice,**info)


def decisions():
    clocks=filled()[1]
    for cut in (80,87):
        bank,samples=trained(cut)
        for n in GROUPS:
            role=controls(study(n))["inspection"].name("S1")
            before=contrast(n,bank,clocks)
            for j,x in [(0,current(n))]+sorted(samples.get(role,{}).items()):
                after=contrast(n,bank,clocks,x)
                if (before["paired"],before["unverified"])!=(after["paired"],after["unverified"]):
                    raise ValueError("A changed stream escaped")
                if after["condition"]!="conditioned" and (
                        before["width"],before["estimated_gain"])!=(after["width"],after["estimated_gain"]):
                    raise ValueError("Unsupported extrapolation")
                yield dict(cutoff=cut,task=n,role=role,signal=j,opening=x,prior=before["width"],
                    prior_s=before["estimated_gain"],old=before["why"],**after,
                    changed=before["width"]!=after["width"])


def freeze(prefix,items):
    prefix.parent.mkdir(parents=True,exist_ok=True)
    relevant=[{k:v for k,v in r.items() if k!="overhead_ms"} for r in items]
    save(prefix,"DECISIONS",relevant)
    if not Path(str(prefix)+"_TIMES.csv").exists():
        save(prefix,"TIMES",[dict(cutoff=r["cutoff"],task=r["task"],signal=r["signal"],
                      ms=r["overhead_ms"]) for r in items])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--prefix",type=Path)
    args=p.parse_args()
    items=list(decisions())
    for row in items:
        if not row["signal"]:
            print(row["cutoff"],row["task"],row["prior"],row["width"],row["condition"],
                  *(round(row[k],4) if row[k] is not None else "-" for k in ("prior_s","estimated_gain")))
    print(len(items),Counter((v["cutoff"],v["changed"],v["condition"]) for v in items))
    if args.prefix:
        freeze(args.prefix,items)
