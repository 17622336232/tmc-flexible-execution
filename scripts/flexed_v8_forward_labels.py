"""Audit permutation sensitivity of the predeclared empirical pressure cases."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from dataclasses import replace
from itertools import permutations
from math import factorial,isclose
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from research.flexed_v8 import panel_timing as timing
from research.flexed_v8.experience import windows,layout_stress
from scripts.flexed_v8_forward_history import frozen,restrict,price,FLAGS,GROUPS,save,filled


def moment(rows):
    return sum(s.weight*s.outcome[0] for s in rows)/sum(s.weight for s in rows)


def decompose(groups):
    members=defaultdict(list)
    for row in groups["empirical"]:
        members[row.block].append(row)
    names=tuple(sorted(members))
    blocks=[members[k] for k in names]
    if not all(isclose(sum(s.weight for s in g),1.) for g in blocks):
        raise ValueError("Unequal layout weight")
    raw=[moment(b) for b in blocks]
    draws=[]
    constants=[]
    for name,values in groups.items():
        if name.startswith("blocks-"):
            ids=Counter(x.key for x in values)
            times=tuple(ids[b[0].key] for b in blocks)
            if (sum(times)!=len(blocks) or any(ids[x.key]!=count
                    for row,count in zip(blocks,times) for x in row)):
                raise ValueError("Not a complete block sample")
            draws.append(times)
        elif name!="orbit":
            constants.append(moment(values))
    return names,raw,draws,min(constants)


def enumerate_labels(groups,fixed):
    names,raw,draws,const=decompose(groups)
    if len(names)>7:
        raise ValueError("Unregistered number of observation blocks")
    def calculate(vals):
        return min(const,min(sum(a*b for a,b in zip(vals,counts))/len(names)
                         for counts in draws))-fixed
    values=[]
    tightened=[]
    for j,ch in enumerate(permutations(range(len(names)))):
        predicted=calculate([raw[i] for i in ch])
        # Independent replay with different labels. Keep the original
        # observation keys so tied durations and chronology are unchanged.
        mapping={names[data]:names[slot] for slot,data in enumerate(ch)}
        samples=[replace(x,block=mapping[x.block]) for x in groups["empirical"]]
        rebuilt=windows(samples,n=len(draws))
        if not rebuilt:
            raise ValueError("No bootstrap windows")
        for k in groups.keys()-rebuilt.keys()-{"orbit"}:
            rebuilt[k]=groups[k]
        observed=min(moment(val) for val in rebuilt.values())-fixed
        if not isclose(observed,predicted,abs_tol=1.e-8):
            raise ValueError("Layout attribution inconsistent")
        values.append(observed)
        if "orbit" in groups:
            rebuilt["orbit"]=layout_stress(rebuilt)
            tightened.append(min(moment(val) for val in rebuilt.values())-fixed)
    if len(values)!=factorial(len(names)):
        raise ValueError("Omitted ordering")
    if tightened and (len(tightened)!=len(values) or
           not all(isclose(x,min(values),abs_tol=1.e-8) for x in tightened)):
        raise ValueError("Corrected comparison depends on the labeling")
    return tightened if tightened else values


def audit(n,bank,times,cut,*,robust=False):
    data={}
    original=timing.choose
    def inspect(reference,candidates,groups,*args,**kwargs):
        if reference=="each" and list(candidates)==["together"]:
            data.update(groups=groups,margin=kwargs["margin"],fixed=kwargs["overhead"])
        return original(reference,candidates,groups,*args,**kwargs)
    def stats(q,args):
        data["ms"]=q["compute_s"]*1000
        data["extra_ms"]=q.get("layout_stress_s",0.)*1000
        data["why"]=q["why"]
    with patch.object(timing,"choose",inspect):
        q=price(n,bank,times,flags=dict(FLAGS,order_safe=robust),inspect=stats)
    return q,data


def inspect_all(cut,times,*,corrected=False):
    bank=frozen(cut)[0]
    for n in GROUPS:
        q,probe=audit(n,bank,times,cut,robust=corrected)
        entry=dict(cutoff=cut,template=n,first=q["width"],decision=q["why"],paid_ms=probe["ms"],
              base=q["estimated_gain"],labels=0,adopt=0,minimum=None,maximum=None)
        if "groups" in probe:
            values=enumerate_labels(probe["groups"],probe["fixed"])
            expected=min(values) if corrected else values[0]
            if not isclose(q["estimated_gain"],expected,abs_tol=1.e-8):
                raise ValueError("Different price in real decision")
            if corrected and not ("orbit" in probe["groups"] and probe["extra_ms"]>0):
                raise ValueError("Missing deployed pressure window")
            entry.update(labels=len(values),adopt=sum(v>probe["margin"] for v in values),
                         minimum=min(values),maximum=max(values))
        if corrected:
            entry.update(extra_ms=probe["extra_ms"])
        yield entry


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("prefix",type=Path)
    parser.add_argument("--corrected",action="store_true")
    args=parser.parse_args()
    times=filled()[1]
    rows=[v for k in (80,87) for v in inspect_all(k,times,corrected=args.corrected)]
    save(args.prefix,"POSITIONS",rows)
    for v in rows:
        if v["labels"]:
            print(v)
