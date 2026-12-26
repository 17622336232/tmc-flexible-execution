"""Post-run sensitivity using only past, role-specific clocks.

Each reachable job keeps its measured action sequence. Standardising service
durations cannot change any observed pass, coverage, schedule or failed
mission. It is not a second run or a prediction of new model outputs.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from statistics import median,mean
from pathlib import Path

from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_joint_protocol import ARM,BASE,PREVIOUS,GROUPS,trial
from scripts.flexed_v8_mobile_analysis import clock_data,overlap_at
from scripts.flexed_v8_cohort_report import save_table


def role(i,job):
    if job["input"].get("instrument"):
        return "confirmation-"+job["instructions_sha256"][:16]+"-"+str(len(job["image_sha256"]))
    return ("entry" if i==0 else "sensor" if job["input"].get("question_photos") else
            "controller")+"-"+str(len(job["image_sha256"]))


def bank():
    durations=defaultdict(lambda:defaultdict(list))
    failed=Counter()
    count=0
    for n in PREVIOUS:
        for method in ARM:
            root=BASE/trial(n)["id"]/method
            p="private/robot/model_calls.jsonl"
            if digest(root/p)!=read(root/"digests.json")[p]:
                raise ValueError("Clock source changed")
            for i,job in enumerate(lines(root/p)):
                if job["model"]!="gpt-6.1-terra" or job["reasoning_effort"]!="medium":
                    raise ValueError("Other model")
                key=role(i,job)
                count+=1
                if job.get("error"):
                    failed[key]+=1
                    continue
                duration=job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"]
                if not 0<duration<46.:
                    raise ValueError("Unexpected clock")
                durations[key][n].append(duration)
    if count!=689:
        raise ValueError("Lost historical attempt")
    clocks={}
    summary=[]
    for key,by in sorted(durations.items()):
        # One central service clock per earlier layout. A missing role is
        # given its whole 0..45 s duration stress range. There is no
        # empirical central estimate in that case.
        a=sorted(median(v) for v in by.values())
        if len(a)>=4:
            k=(len(a)-1)//4
            clocks[key]=(a[k],median(a),a[-1-k])
        lo,mid,hi=clocks.get(key,(0.,"",45.))
        summary.append(dict(role=key,layouts=len(a),measured=sum(map(len,by.values())),failed=failed[key],
                            lower=lo,middle=mid,upper=hi))
    return clocks,summary


def terms(n,method,clocks,*,contract=trial):
    ep=BASE/contract(n)["id"]/method
    grade=read(ep/"grade.json")
    jobs,physical,unclosed=clock_data(ep)
    raw=lines(ep/"private/robot/model_calls.jsonl")
    if not grade["strict"]:
        return contract(n)["deadline"],{},set()
    if unclosed or len(jobs)!=len(raw) or not jobs:
        raise ValueError("Not a closed trace")
    fixed=grade["elapsed_s"]-grade["wait_s"]
    clocks_by_role=defaultdict(lambda:[0.,0.,0.])
    gaps=set()
    for i,(span,j) in enumerate(zip(jobs,raw)):
        name=role(i,j)
        if name not in clocks:
            gaps.add(name)
        for k,d in enumerate(clocks.get(name,(0.,22.5,45.))):
            left=d-overlap_at([span],physical,method,d)
            if not -.00001<=left<=d+.00001:
                raise ValueError("Unexplained service interval")
            clocks_by_role[name][k]+=max(0.,left)
    if fixed+sum(max(a) for a in clocks_by_role.values())>=contract(n)["deadline"]:
        raise ValueError("Deadline prevents additive decomposition")
    return fixed,dict(clocks_by_role),gaps


def contrast(left,right):
    """Min, middle and max over all common, discrete service scenarios.

    The same role receives the same clock in both traces. The total is
    an additive function of per-role net blocking. Min and max over the
    product are the sum of per-role extrema; no favourable selection
    of per-arm service times. A zero-mean declaration is not imputed
    for an unsupported timing role.
    """
    base=left[0]-right[0]
    low=mid=high=base
    names=set(left[1])|set(right[1])
    for k in names:
        a,b=(v[1].get(k,(0.,0.,0.)) for v in (left,right))
        delta=[x-y for x,y in zip(a,b)]
        low+=min(delta)
        mid+=delta[1]
        high+=max(delta)
    gaps=left[2]|right[2]
    return dict(supported=not gaps,missing=" ".join(sorted(gaps)),low_s=round(low,6),
                middle_s=round(mid,6) if not gaps else "",high_s=round(high,6))


def pooled(traces):
    if not traces:
        raise ValueError("Empty sample")
    a=mean(t[0] for t in traces)
    roles=set().union(*(t[1] for t in traces))
    slots={k:tuple(mean(t[1].get(k,(0.,0.,0.))[j] for t in traces) for j in range(3)) for k in roles}
    return a,slots,set().union(*(t[2] for t in traces))


def compare(groups,clocks,*,contract=trial):
    data={(n,m):terms(n,m,clocks,contract=contract) for n in groups for m in ARM}
    for ref in ARM[:-1]:
        for n in groups:
            yield dict(group=n,reference=ref,**contrast(data[n,ref],data[n,"flexed"]))
        yield dict(group="mean",reference=ref,**contrast(*(pooled([data[n,m] for n in groups])
                                 for m in (ref,"flexed"))))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--end",type=int,choices=GROUPS,default=GROUPS[-1])
    ap.add_argument("--table",type=Path)
    ap.add_argument("--history",type=Path)
    opt=ap.parse_args()
    source,summary=bank()
    selected=GROUPS[:GROUPS.index(opt.end)+1]
    rows=list(compare(selected,source))
    if opt.history:
        save_table(opt.history,summary)
    if opt.table:
        save_table(opt.table,rows)
    for r in rows:
        print(*r.values())
