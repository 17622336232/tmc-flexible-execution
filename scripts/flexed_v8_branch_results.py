"""Read the registered future decision trial; the learner cannot call this code."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_stream_missions import prepare,panels_of_results
from scripts.flexed_v8_bundle_results import panel,prefix_check,PHASES,design
from scripts.flexed_v8_branch_omit import logged,calls,programs,lines,key,digest,save
from scripts.flexed_v8_branch_trials import GROUPS,positions

STREAM=Path("outputs/flexed-v8/evidence-order-01/strict01.jsonl")
SOURCE="1806298c4eb9efeb22072903231d0528d1fc7950e3fa02f39a15892490e46c41"
OMIT="c8ca90240e0db6edeb5996253e969370adf769a0a3fa599ff11f12648418a45a"
PAPERS=("srdrone","typefly","reverse-srdrone","reverse-typefly","whole")
LIMIT=720.


def seconds(r):
    return r["elapsed"] if r["complete"] else LIMIT


def archive(home,seal=True):
    menus,info=programs()
    original=logged(home/"branch01.jsonl",menus,seal=seal)
    path=home/"check01.jsonl"
    if (seal and digest(path)!=OMIT) or digest(STREAM)!=SOURCE:
        raise ValueError("Changed sealed control")
    mapping,appointments=calls(menus)
    checks=lines(path)
    if [key(v)+(v["change"],) for v in checks]!=appointments:
        raise ValueError("Missing held-out position")
    check={key(v)+(v["change"],):v for v in checks}
    lookup={k:check[k[:-1]+(ref[0],)] for k,ref in mapping.items()}
    chosen,_,expected=prepare()
    papers,tables=panels_of_results(STREAM,chosen,expected)
    base=tables["strict"]
    roster=positions(menus)
    if len(base)!=490 or set(base)!=set(roster):
        raise ValueError("Different development conditions")
    widths={v["task"]:v["width"] for v in info}
    if any(widths[k[0]]!=v["width"] for k,v in base.items()):
        raise ValueError("First decision changed, register a new full contrast")
    matches={}
    for k,q in list(original.items())+list(check.items()):
        if q["actual_requests"]:
            raise ValueError("Wrong source")
        if not q["complete"]:
            continue
        ref=base[k[:-1]]
        if (q.get("thin") or q.get("missing") or not q["reviewed"] or q["legs"][-1]!="H"
          or q.get("reported")!=ref.get("reported") or q["fields"]!=ref["fields"] or
          q["elapsed"]>LIMIT or q["calls"]>14 or q.get("supported") or
          not q["clipped"] and widths[k[0]]!=q["width"]):
            raise ValueError("Unpaired retained duty")
        prefix_check(q,{} if q["clipped"] else matches.setdefault(k[-1],{}))
        if k in check and check[k] is q:
            note=q["last"][0]
            if (note["stage"]!="pending" or set(note["visible"])!={"S1","S2","S3"} or
                   any(note["visible"]["S"+str(j+1)]!=(v=="1") for j,v in enumerate(k[1][:3]))):
                raise ValueError("No prefix proof")
            if k[-1]!="off" and note.get("effect")=="reweighted":
                expected=mapping[k][2]
                if abs(note["conditional"]-expected)>1.e-10:
                    raise ValueError("Missing price basis")
    data={name:{k:original.get(k+(name,),r) for k,r in base.items()} for name in ("off","on")}
    for name in PAPERS:
        data[name]={k:panel(papers,k[:4],name) for k in base}
    return data,menus,mapping,lookup,original


def summaries(data,methods=None):
    space=design()
    for task in ("all",*GROUPS):
        for t in ("all",*PHASES):
            for weight in ("design","distinct"):
                for label in methods or data:
                    items=data[label]
                    rows=[k for k in items if task in ("all",k[0]) and t in ("all",k[3])]
                    if not rows:
                        continue
                    total=Counter()
                    prob={}
                    for k in rows:
                        prob[k]=space[k[0]].count(k[1]) if weight=="design" else 1
                        total[k[0]]+=prob[k]
                    def avg(fn):
                        return sum(fn(k)*prob[k]/total[k[0]] for k in rows)/len(total)
                    def metric(field):
                        if all(field in items[k] for k in rows):
                            return avg(lambda k:items[k][field])
                    def delta(name):
                        return avg(lambda k:seconds(data[name][k])-seconds(items[k]))
                    yield dict(task=task,clock=t,weight=weight,method=label,cells=len(rows),
                         completed=sum(items[k]["complete"] for k in rows),capped=avg(lambda k:seconds(items[k])),
                         wait=metric("wait"),movement=metric("travel"),calls=metric("calls"),photos=metric("shots"),
                         early=metric("P"),other=metric("G"),adopted=metric("used"),calculation=metric("cpu_ms"),
                         vs_old=delta("off"),vs_tree=delta("srdrone"),vs_script=delta("typefly"),
                         vs_reverse_tree=delta("reverse-srdrone"),vs_whole=delta("whole"))


def changed(a,b,k):
    if not a["complete"] or not b["complete"]:
        return None
    return a[k]!=b[k]


def effects(data,lookup,original):
    for k in data["off"]:
        n,m,f,t,_=k
        if k+("off",) not in original:
            continue
        a,b=(data[x][k] for x in ("off","on"))
        memo=[]
        for label in ("off","on"):
            v=lookup.get(k+(label,))
            memo.append((v["last"] or [{}])[0] if v else {})
        def saving(tag):
            return a[tag]-b[tag] if tag in a and tag in b else None
        yield dict(task=n,signal=m,second=f,clock=t,complete=a["complete"] and b["complete"],
           flight=changed(a,b,"legs"),order=changed(a,b,"observed"),pending=changed(a,b,"pending_actions"),
           query=changed(a,b,"calls"),adoption=changed(a,b,"used"),actual=seconds(a)-seconds(b),
           motion=saving("travel"),wait=saving("wait"),shots=saving("shots"),cpu_ms=saving("cpu_ms"),
           old_choice=memo[0].get("chosen"),new_choice=memo[1].get("chosen"),reason=memo[1].get("why"),
           old_p=memo[1].get("empirical"),new_p=memo[1].get("conditional"),
           clip=a.get("clipped",0)+b.get("clipped",0),feasible_before=memo[0].get("gain_known"),
           feasible_after=memo[1].get("gain_known"))


def fidelity(lookup,original):
    for job,v in lookup.items():
        if job not in original:
            continue
        n,m,f,t,_,a=job
        b=original[job]
        yield dict(task=n,signal=m,second=f,clock=t,variant=a,
               same=all(changed(b,v,j) is False for j in
                         ("observed","legs","pending_actions","shots","calls","used","fields")),
               error=seconds(v)-seconds(b),clipped=v.get("clipped",0))


def omit(data,menus,lookup):
    for n,opts in menus.items():
        if "on" not in opts:
            continue
        for label in opts:
            if not label.startswith("without-"):
                continue
            same={}
            for k,r in data["on"].items():
                if k[0]==n:
                    same[k]=lookup.get(k+(label,),lookup.get(k+("on",),r))
            use=dict(data)
            use["minus"]=same
            use["all_history"]={k:lookup.get(k+("on",),data["on"][k]) for k in same}
            use["off"]={k:lookup.get(k+("off",),data["off"][k]) for k in same}
            comp=[r for r in summaries(use,("minus","all_history"))
                  if r["task"]==n and r["clock"]=="all" and r["weight"]=="design"]
            a,b=comp
            yield dict(task=n,removed=label.split("-")[1],changes=sum(bool(changed(
                     r,use["all_history"][k],"pending_actions")) for k,r in same.items()),
                     costs=a["capped"],vs_off=a["vs_old"],vs_all=b["capped"]-a["capped"],
                     clips=sum(r.get("clipped",0) for r in same.values()),passed=a["completed"])


def result(home,prefix,seal=True):
    data,menus,_,lookup,original=archive(home,seal)
    costs=list(summaries(data))
    changes=list(effects(data,lookup,original))
    trials=list(fidelity(lookup,original))
    leave=list(omit(data,menus,lookup))
    for name,rows in (("COSTS",costs),("PAIRS",changes),("MATCH",trials),("OMIT",leave)):
        save(prefix,name,rows)
    print(len(trials),sum(x["same"] for x in trials))
    for r in costs:
        if (r["clock"]=="all" and r["weight"]=="design" and
           (r["task"]=="all" or r["method"]=="on")):
            print(r["task"],r["method"],*(round(r[k],4) for k in
                  ("capped","wait","calls","vs_old","vs_tree","vs_script","vs_reverse_tree")))
    for n in sorted({v["task"] for v in leave}):
        rows=[v for v in leave if v["task"]==n]
        print(n,len(rows),min(v["vs_off"] for v in rows),max(v["vs_off"] for v in rows),
              sum(bool(v["changes"]) for v in rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("home",type=Path)
    p.add_argument("prefix",type=Path)
    p.add_argument("--unsealed",action="store_true")
    opt=p.parse_args()
    result(opt.home,opt.prefix,not opt.unsealed)
