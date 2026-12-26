"""How much remains at one decision boundary under the fixed action set?

Post hoc opportunities only, never executable performance or planner data.
For each past revealed prefix, report the best fixed alternative, the gain
when told a future clock, and the larger number requiring the hidden answer.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path

from scripts.flexed_v8_window_control import (POLICIES,TASKS,POSITIONS,save_table)
from scripts.flexed_v8_last_window import (observations,weight,PREVIOUS,SOURCES,GROUPS,PACE,parts)
from scripts.flexed_v8_shared_clock import verify


def cells(book,position):
    rows={}
    for k,r in book.items():
        if r["site"]==position and r["method"] in POLICIES:
            rows.setdefault(k[:3],{})[r["method"]]=r
    if any(set(v)!=set(POLICIES) for v in rows.values()):
        raise ValueError("Unmatched action")
    return rows


def statistic(cases,weights,position):
    mass=sum(weights.values())
    def avg(fn):
        return sum(fn(cases[k])*s for k,s in weights.items())/mass
    def difference(a,base="current"):
        return avg(lambda x:x[base]["elapsed"]-x[a]["elapsed"])
    def ceiling(sieve):
        cuts=defaultdict(Counter)
        for k,w in weights.items():
            r=cases[k]
            cell=cuts[sieve(k)]
            for a in POLICIES:
                cell[a]+=(r["current"]["elapsed"]-r[a]["elapsed"])*w
        return sum(max(d.values()) for d in cuts.values())/mass
    def favorable(method,positive):
        j=int(position[1])-1
        signs={k:w for k,w in weights.items() if int(k[2][j])==positive and w>0.}
        if not signs:
            return ""
        return sum((cases[k]["current"]["elapsed"]-cases[k][method]["elapsed"])*w
                   for k,w in signs.items())/sum(signs.values())
    i=int(position[1])-1
    def indicator(action,label):
        return avg(lambda d:d[action][label])
    total=avg(lambda x:x["current"]["elapsed"])
    fixed=ceiling(lambda k:(k[0],))
    prefix=ceiling(lambda k:(k[0],k[2][:i]))
    clock=ceiling(lambda k:(k[0],k[2][:i],k[1]))
    hindsight=ceiling(lambda k:k)
    if not 0<=fixed<=prefix+1.e-8 or prefix>clock+1.e-8 or clock>hindsight+1.e-8:
        raise ValueError("Inconsistent information bound")
    result=dict(positions=len(weights),base_s=total,
           wait_s=difference("wait"),local_s=difference("local"),continue_s=difference("continue"),
           forward_s=difference("forward"),on_hit_local_s=favorable("local",1),
           on_miss_local_s=favorable("local",0),on_hit_continue_s=favorable("continue",1),
           on_miss_continue_s=favorable("continue",0),
           base_early=indicator("current","local_shot"),base_adopted=indicator("current","adopted"),
           local_early=indicator("local","local_shot"),local_adopted=indicator("local","adopted"),
           continued=avg(lambda x:bool(x["continue"]["second"])),
           fixed_s=fixed,prefix_s=prefix,known_clock_s=clock,oracle_s=hindsight,
           oracle_fraction=hindsight/total,
           worst_loss_s=max(max(r[a]["elapsed"]-r["current"]["elapsed"] for a in POLICIES)
                         for k,r in cases.items() if k in weights))
    return {k:round(v,6) if isinstance(v,float) else v for k,v in result.items()}


def tables(source,position,history):
    priors={tag:weight(history,nums) for tag,nums in
                       (("prior",PREVIOUS),("joint-01",SOURCES),("field-02",GROUPS))}
    rows=cells(source,position)
    for label in ("observed","simulated"):
        selected={k:v for k,v in rows.items() if k[1].startswith("record-")== (label=="observed")}
        for group in (*TASKS,"all"):
            scope={k:v for k,v in selected.items() if group=="all" or k[0]==group}
            sizes=Counter((n,c) for n,c,m in scope)
            if not sizes or set(sizes.values())!={16}:
                raise ValueError("Unobserved action set")
            repeats=Counter(n for n,c in sizes)
            for mix in ("balanced","zero","one","many",*priors):
                weights={}
                for k in scope:
                    n,c,m=k
                    p=1./16
                    if mix in priors:
                        masks=priors[mix][n]
                        p=masks.count(m)/len(masks)
                    elif mix!="balanced" and mix!=("zero","one","many")[min(2,m.count("1"))]:
                        p=0.
                    if p:
                        weights[k]=p/repeats[n]
                if mix in priors and abs(sum(weights.values())-len(repeats))>1.e-7:
                    raise ValueError("Missing historical mass")
                yield dict(panel=label,site=position,group=group,distribution=mix,
                     **statistic(scope,weights,position))


def archive(path,early):
    data=[json.loads(line) for line in path.read_text().splitlines()]
    return verify(data,early)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("arm",choices=("early","last"))
    p.add_argument("data",type=Path)
    p.add_argument("table",type=Path)
    p.add_argument("--clock-table",type=Path)
    a=p.parse_args()
    early=a.arm=="early"
    history=list(observations())
    source=archive(a.data,early)
    summary=[r for s in (POSITIONS if early else ("S4",)) for r in tables(source,s,history)]
    save_table(a.table,summary)
    if a.clock_table:
        if early:
            raise ValueError("No clock intervention here")
        save_table(a.clock_table,list(parts(source,(*POLICIES,*PACE),history)))
    for s in summary:
        if s["distribution"] in ("balanced","prior","field-02") and s["group"]=="all":
            print(*(s[k] for k in ("panel","site","distribution","base_s","local_s",
                         "continue_s","forward_s","prefix_s","known_clock_s","oracle_s")))
