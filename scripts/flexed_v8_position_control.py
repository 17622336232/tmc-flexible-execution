"""Early material treatment at the same authorized four-image release."""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from research.flexed_v8 import material_execution as live, conditional_choice as choice
from scripts import flexed_v8_shift_trial as original
from scripts.flexed_v8_shift_trial import digest, run, train, sealed
from scripts.flexed_v8_slot_series import identity

LOCK = "00469123863b23e8efb9e605b56fa0c39e9c078d4f9214d6aace839f0a9eac9e"
TARGET = train.HOME/"location01.jsonl"
MODES = ("exchangeable","nearest","wait")
BASE = live.select
COMPARE = choice.compare


def exchange(groups,plan,schema,group,field):
    """Average each *historical* release pattern over equivalent positions.

    Keep block membership and the complete timing vector. A new position
    inside a sample is not another independent history or new permission.
    """
    table = {}
    for s in groups["empirical"]:
        if s.key in table:
            raise ValueError("Duplicated historical observation")
        signs = choice.project(plan,schema,group,field,s)
        if signs is None or len(set(signs))==1:
            table[s.key] = (s,)
            continue
        if len(signs)!=4 or len(s.outcome)!=4:
            raise ValueError("Only full primary releases are exchangeable")
        # The score depends only on the projected Boolean vector. Every
        # distinct one occurs equally often among the 24 permutations.
        positive = tuple(v for v,b in zip(s.outcome,signs) if b)
        negative = tuple(v for v,b in zip(s.outcome,signs) if not b)
        variants = {}
        for selected in combinations(range(4),len(positive)):
            yes,no = iter(positive),iter(negative)
            data = tuple(next(yes) if k in selected else next(no) for k in range(4))
            other = replace(s,outcome=data)
            key = choice.project(plan,schema,group,field,other)
            if key != tuple(i in selected for i in range(4)):
                raise ValueError("Non-exchangeable returned duty")
            variants.setdefault(key,other)
        table[s.key] = tuple(replace(v,key=(s.key,i),weight=s.weight/len(variants))
                             for i,v in enumerate(variants.values()))
    result = {}
    for name,rows in groups.items():
        result[name] = [v for x in rows for v in table[x.key]]
    return result


def stripped(a,b,worlds,routes,other,group,schema,field,groups,calendar,*,bank,**kw):
    p = calendar.plan
    eligible = (calendar.options.get("panel_outcomes") and tuple(group)==tuple(p.order)
                and len(group)==4 and not p.collective and not p.named
                and choice.use_observations(calendar,field,len(group)))
    if eligible:
        tag = (id(groups),p,group,field)
        if tag not in bank:
            bank[tag] = groups,exchange(groups,p,schema,group,field)
        groups = bank[tag][1]
    result = COMPARE(a,b,worlds,routes,other,group,schema,field,groups,calendar,**kw)
    result["location_removed"] = bool(eligible)
    if (eligible and result.get("permuted") is not None and
            abs(result["permuted"]-result["empirical"])>1.e-7):
        raise ValueError("Permutation did not preserve count and time")
    return result


def treatment(mode,events):
    if mode not in MODES:
        raise ValueError("Unregistered option")
    def select(p,known,later,f,s,c,o,age,allowed,*,stored=(),until=None,remote=None):
        def default(options):
            return BASE(p,known,later,f,s,c,options,age,allowed,stored=stored,until=until,remote=remote)
        if (not p.batch or p.next(known,later)!=p.order or known or stored or
                remote is not None or f.at!=p.order[-1] or not f.pending):
            return default(o)
        if mode=="wait":
            q = dict(selected="W",why="wait-for-primary-receipt",delayed=later,elapsed=age)
        elif mode=="nearest":
            q = default(dict(o,fixed_pending="local-first"))
            if q["selected"]!="W" and q.get("target")!=choice.opposite(f.at):
                raise ValueError("Unmatched nearest location")
        else:
            bank = {}
            def anonymous(*args,**kw):
                return stripped(*args,bank=bank,**kw)
            with patch.object(choice,"compare",anonymous):
                q = default(o)
        scores = q.get("scores",{})
        events.append(dict(sites=p.order, visible=tuple(sorted(known)), at=f.at,
                     selected=q["selected"], target=q.get("target"), reason=q["why"],
                     certified=bool(q.get("proof",{}).get("ok")),
                     scored=len(scores), averaged=sum(x.get("location_removed",False) for x in scores.values()),
                     restricted=sum(x.get("excluded") in ("quote-window-ended","calculation-limit")
                                    for x in scores.values())))
        return q
    return select


@lru_cache(None)
def controls():
    base,_ = sealed(original.TARGET,list(original.tasks()),original.signature())
    table = {}
    for r in base:
        if r["arm"]!="survey" or not r["phase"].startswith("base/"):
            continue
        if not r["complete"]:
            raise ValueError("Unexpected reference failure")
        first = r["decisions_live"][0]
        if r["width"]!=4 or not first["options"]:
            continue
        if (first["seen"] or first["step"]!=2 or set(first["options"])!={"P","P-D3","P-D2","P-D1"}
                or not first["proven"] or first["group"]!=list(original.probe.source.PREFIX)):
            raise ValueError("Mismatched waiting opportunity")
        table[identity(r)[:-1]] = r
    if len(table)!=260 or {k[0] for k in table}!={82,83,85,86}:
        raise ValueError("Incomplete intervention")
    return table


def signature():
    if digest(Path("docs/FLEXED_V8_POSITION_CONTROL.md"))!=LOCK:
        raise ValueError("Changed experiment")
    return sha256((LOCK+digest(Path(__file__))+original.signature()+digest(original.TARGET)).encode()).hexdigest()


def tasks():
    for i,key in enumerate(controls()):
        for j in range(len(MODES)):
            yield key+(MODES[(i+j)%len(MODES)],)


def evaluate(job):
    mode = job[-1]
    events = []
    with patch.object(live,"select",treatment(mode,events)):
        row = original.evaluate(job[:-1]+("survey",))
    return dict(row,arm=mode,position_events=events)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--stop-after",type=int)
    args = p.parse_args()
    run(TARGET,tasks,evaluate,signature,args.workers,args.stop_after)
