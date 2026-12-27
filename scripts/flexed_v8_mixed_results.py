"""Results on all scheduled masks and matched arms. No new online calls."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean
import json

from scripts.flexed_v8_mixed_compare import (prepare,problem,jobs,execute,PHASES,GROUPS,
                                              ALL,design,digest,save,lines)
from scripts.flexed_v8_connector_clocks import REGISTER,RIG,read,inspect_all,independent
from scripts.flexed_v8_calibrated_follow import overlaid

SEALED="2e924203fea88dfa54d980d649e358d926d44351525dec013a9ac80b3ca115b8"
PRIOR="1dfb4b9e78be33ba42059aa0b9764aa25d5955d23a1ab1330dc55f7c172f8391"


def motion():
    q=read(REGISTER)
    r=inspect_all(q)
    if (r!=read(RIG/"summary.json") or digest(RIG/"summary.json")!=PRIOR or r["calls"]
             or any("failure" in v for v in r["rows"].values())):
        raise ValueError("Prior CPU calibration changed")
    pat=("D2","S1")
    pool={}
    for name,row in r["rows"].items():
        if q["cases"][name]["scene"]=="campus":
            edges=[dict(e,kind="move",circuit=1) for e in row["legs"] if (e["source"],e["target"])==pat]
            if len(edges)!=2:
                raise ValueError("Physical support changed")
            pool[name]=dict(scene="campus",calls=0,intervals=edges)
    movement,=independent(pool)
    if movement["layouts"]!=4 or movement["trips"]!=8 or movement["indirect"]:
        raise ValueError("Different direction or source")
    return movement


def initial(folder):
    raw=folder/"live01.jsonl"
    if digest(raw)!=SEALED:
        raise ValueError("Original control population changed")
    return lines(raw)


def filled():
    cache=list(prepare())
    cache[1]=overlaid(cache[1],[motion()],"backfill")
    return cache


def key(r):
    return r["task"],r["mask"],r["phase"],r["arm"]


def affected(rows):
    for r in rows:
        if not r["thin"] and not r["missing"]:
            continue
        if (r["task"]!=84 or r["arm"] not in ("prefetch","local") or
              ("D2","S1") not in zip(["H"]+r["legs"],r["legs"])):
            raise ValueError("Additional unknown leg")
        yield key(r)


def backfill(folder,path):
    raw=initial(folder)
    needed=list(affected(raw))
    if len(needed)!=27:
        raise ValueError("Verify the missing positions")
    params=problem(84,filled())
    with path.open("x") as out:
        for n,m,p,a in needed:
            v=execute(params,m,p,a)
            print(json.dumps(dict(task=n,arm=a,**v),allow_nan=False),file=out,flush=True)


def joined(folder,path):
    original=initial(folder)
    extra=lines(path)
    data={key(r):r for r in original}
    amended={key(r):r for r in extra}
    if len(amended)!=len(extra) or set(amended)!=set(affected(original)):
        raise ValueError("Missing or unrelated replacement")
    for k,v in amended.items():
        if any(v[f]!=data[k][f] for f in ("release","asked","shots","calls","legs","mixed_questions")):
            raise ValueError("Physical timing changed a decision")
    data.update(amended)
    if len(data)!=len(original):
        raise ValueError("Duplicate trial")
    return data


def checked(data,cache):
    dist=design()
    expected={(n,m,t,k) for n in GROUPS for m,t,k in jobs(problem(n,cache),dist[n])}
    if len(data)!=2630 or set(data)!=expected:
        raise ValueError("Missing version or arm")
    causal={}
    for (n,m,t,k),v in data.items():
        if (not v["complete"] or v["missing"] or v["thin"] or v.get("clipped") or
                v["legs"][-1]!="H" or v["calls"]>14 or v["elapsed"]>720 or v["travel"]>240):
            raise ValueError(("Unverified price or terminal",n,m,t,k))
        if k=="automatic":
            ref=data[n,m,t,"standard"]
            if v["mixed"] or any(v[x]!=ref[x] for x in ("legs","calls","asked","widths","shots","release")):
                raise ValueError("A new online service role got unsupported credit")
        if k not in ALL[2:]:
            continue
        if v["calls"]!=1+len(v["asked"]) or v["fields"]!=sum(v["widths"]):
            raise ValueError("Uncharged or unused readings")
        for j,at,visible,options,choice in v["decisions"]:
            # Only a returned observation may affect selection. Do not
            # key the decision by an unreleased value or by the task seed.
            prefix=tuple(tuple(q) for q in v["asked"][:j-2])
            if sorted(visible)!=sorted(x for group in prefix for x in group):
                raise ValueError("Receipt precedes its source")
            facts=tuple((x,m[int(x[1:])-1] if x.startswith("S") else "read") for x in visible)
            location=n,t,k,at,prefix,facts
            if causal.setdefault(location,(options,choice))!=(options,choice):
                raise ValueError("Changed without new evidence")
    return len(causal)


def changes(data):
    rows={}
    for k,r in data.items():
        if not r.get("mixed"):
            continue
        # Shared actions, same controller and choices. Verify a unique
        # execution once, even when other intervention names reproduce it.
        n,m,t,a=k
        fingerprint=(n,m,t,tuple(tuple(g) for g in r["asked"]),tuple(r["legs"]))
        rows.setdefault(fingerprint,k)
    return list(rows.values())


def sensitivity(book,cache,path):
    tasks={n:problem(n,cache) for n in GROUPS}
    with path.open("x") as out:
        for n,m,t,a in changes(book):
            v=execute(tasks[n],m,t,a,duration=16.)
            print(json.dumps(dict(task=n,arm=a,**v),allow_nan=False),file=out,flush=True)


def measured(data,extra):
    keys=changes(data)
    watch={key(r):r for r in extra}
    if len(watch)!=len(extra) or set(watch)!=set(keys):
        raise ValueError("Missing slower responses")
    for k in keys:
        p=data[k]
        q=watch[k]
        err=(q["elapsed"]-p["elapsed"])-(16.*p["mixed"]-p["mixed_s"])
        if (q["missing"] or q["thin"] or not q["complete"] or q["clipped"] or abs(err)>.1 or
                any(p[t]!=q[t] for t in ("legs","asked","widths","calls","shots","mixed_questions"))):
            raise ValueError(("Changed successor at slow clock",k,err))
        yield dict(task=k[0],mask=k[1],clock=k[2],method=k[3],mixed_calls=p["mixed"],
                   seconds=p["elapsed"],slow=q["elapsed"],delta_residual_s=err)


def task_table(data,pop):
    for n in GROUPS:
        methods=sorted({k[3] for k in data if k[0]==n})
        for a in methods:
            for setting in ("all",*PHASES):
                groups=[(n,m,t) for m in pop[n] for t in PHASES if setting in (t,"all")]
                def avg(attr,arm=a,default=0):
                    return mean(data[i+(arm,)].get(attr,default) for i in groups)
                mixed=avg("mixed")
                def gain(arm):
                    return avg("elapsed",arm)-avg("elapsed")
                def limit(arm):
                    return (avg("mixed_s")+gain(arm))/mixed if mixed else None
                yield dict(task=n,arm=a,clock=setting,cells=len(set(groups)),elapsed=avg("elapsed"),
                     wait=avg("wait"),motion=avg("travel"),shots=avg("shots"),calls=avg("calls"),
                     enabled_fraction=mean(bool(data[i+(a,)].get("offers")) for i in groups),
                     combinations=mixed,joined=mean(bool(data[i+(a,)].get("mixed")) for i in groups),
                     cpu_ms=avg("cpu_ms") if a not in ("srdrone","typefly") and not a.startswith("reverse-") else None,
                     gain_s=gain("automatic"),gain_tree=gain("srdrone"),gain_script=gain("typefly"),
                     fewer_calls=avg("calls","automatic")-avg("calls"),
                     wait_gain=avg("wait","automatic")-avg("wait"),
                     mixed_s=avg("mixed_s")/mixed if mixed else None,
                     max_vs_current=limit("automatic"),max_vs_tree=limit("srdrone"),
                     max_vs_script=limit("typefly"))


def overall(table):
    entries={(x["task"],x["arm"],x["clock"]):x for x in table}
    for p in ("all",*PHASES):
        for method in (*ALL,"reverse-srdrone","reverse-typefly"):
            rows=[entries[n,method,p] if (n,method,p) in entries
                  else entries[n,method.split("-")[-1],p] for n in GROUPS]
            avg=lambda k:mean(x[k] for x in rows)
            yield dict(clock=p,arm=method,elapsed=avg("elapsed"),wait=avg("wait"),
                       calls=avg("calls"),shots=avg("shots"),motion=avg("motion"),
                       interventions=avg("joined"),gain_s=avg("gain_s"),gain_tree=avg("gain_tree"),
                       gain_script=avg("gain_script"),fewer_calls=avg("fewer_calls"))


def crossovers(data):
    for (n,m,t,k),v in sorted(data.items()):
        if not v.get("mixed"):
            continue
        def gain(other):
            return data[n,m,t,other]["elapsed"]-v["elapsed"]
        def line(other):
            return (gain(other)+v["mixed_s"])/v["mixed"]
        base=data[n,m,t,"automatic"]
        yield dict(task=n,mask=m,clock=t,control=k,material=" / ".join(" ".join(x) for x in v["mixed_questions"]),
                    calls=v["calls"],saved_calls=base["calls"]-v["calls"],extra_shots=v["shots"]-base["shots"],
                    issued=v["mixed"],elapsed=v["elapsed"],gain=gain("automatic"),
                    wait_delta=base["wait"]-v["wait"],travel_delta=base["travel"]-v["travel"],
                    service_s=v["mixed_s"]/v["mixed"],max_vs_current=line("automatic"),
                    max_vs_tree=line("srdrone"),max_vs_script=line("typefly"))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("name")
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    prefix=args.folder/args.name
    cache=filled()
    original=joined(args.folder,args.folder/"support01.jsonl")
    print("Visible decisions",checked(original,cache),flush=True)
    slow=prefix.with_suffix(".jsonl")
    if not args.read:
        sensitivity(original,cache,slow)
    changed=list(measured(original,lines(slow)))
    table=list(task_table(original,design()))
    save(prefix,"MOTION",[motion()])
    save(prefix,"TEST",changed)
    save(prefix,"TASKS",table)
    save(prefix,"MATRIX",overall(table))
    save(prefix,"LIMITS",crossovers(original))
    print("Verified",len(original),len(changed))
