"""Pre-evaluation simulation calibration for one visible controller contract.

Historical readings set only a distribution over training situations. The
action hook sees a certified instrument tag and its aggregate forecasts.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from statistics import mean
import gc,json

from scripts import flexed_v8_whole_program as method
from scripts import flexed_v8_window_lab as prior
from scripts.flexed_v8_slot_controls import lab,MaterialWork,monitor
from scripts.flexed_v8_custody_prior import layout,FULL,instruction
from scripts.flexed_v8_slot_series import run,digest,sealed,identity
from scripts.flexed_v8_chronology import save,first,paired_choice

LOCK="0062f8a068cdacf102559ebe03f063ec4efe02a0d278211fa9a8fc851a09ab3c"
HOME=first.HOME
DATA=HOME/"whole01.jsonl"
FIXED=HOME/"whole02.jsonl"
original_charge=lab.charge


def signature():
    if digest(Path("docs/FLEXED_V8_WHOLE_CALIBRATION.md"))!=LOCK:
        raise ValueError("Changed whole-program calibration")
    return sha256((LOCK+prior.signature()+digest(Path(__file__))+digest(Path(method.__file__))).encode()).hexdigest()


@lru_cache(None)
def histories():
    bank=lab.support()
    signals={}
    for b,items in bank.blocks:
        for i,(stream,four) in enumerate(items):
            profile="%s.%d"%(b,i)
            signals[profile]=b,tuple((u+r,u) for u,r in stream),(sum(four),four[0])
    duties={}
    for n,(cfg,menus,*_) in lab.sim.parameters(80).items():
        camera=menus["flexed"].settings["inspection"]
        if getattr(camera,"single_target",False):
            continue
        if getattr(camera,"collective",False):
            jobs=[]
            for i in FULL:
                if i>80:
                    break
                item=layout(i,instruction(camera),camera.name("S1"))
                if item and item["status"]=="complete":
                    sites=lab.probe.source.PREFIX
                    measured=dict(zip(sites,item["readings"]))
                    if not all(camera.valid(camera.first,x) for x in measured.values()):
                        raise ValueError("Foreign collective role")
                    released=camera.released(sites,measured)
                    jobs.append((str(i),tuple(k in released for k in sites)))
        else:
            jobs=prior.history()[camera]
        keyed={source:"".join("1" if z else "0" for z in flags) for source,flags in jobs}
        if len(keyed)!=len(jobs) or any(int(k)>80 for k in keyed):
            raise ValueError("Repeated or late exposure")
        duties[n]=keyed
    return signals,duties


def tasks():
    times,examples=histories()
    for n,rows in examples.items():
        # The verifier can vary the remaining fixture; it is unrelated
        # to timing. Use one fixed lawful fixture per training scenario.
        for mask in sorted(set(rows.values())):
            for i,clock in enumerate(times):
                for j in range(2):
                    yield n,mask,("0100" if n in lab.sim.CAMPUS else ""),clock,method.ARMS[(i+j)%2]


def training_charge(task,name,group,earlier):
    if group[0].startswith("D"):
        return original_charge(task,"ordinary",group,earlier)
    if not all(k.startswith("S") for k in group):
        raise ValueError("Unmatched training shape")
    _,stream,merged=histories()[0][name]
    count=sum(k.startswith("S") for qs in earlier for k in qs)
    if (len(group) not in (1,4) or tuple(group)!=lab.probe.source.PREFIX[count:count+len(group)]):
        raise ValueError("Unpriced inspection order")
    return (*(merged if len(group)==4 else stream[count]),0)


def execute(job,charge,*,intervention=None,profile=None):
    gc.collect(0)
    gc.collect(1)
    n,m,f,name,treatment=job
    times,answers,offers,audit=[],[],[],[]
    def bind(*a,**kwargs):
        q=method.quote(*a,profile=profile,intervention=intervention,
                       instrument=method.INSTRUMENT,**kwargs)
        offers.append(q)
        return q
    camera=lab.sensor(lab.sim.Camera,n,name,times,answers)
    with patch.object(lab,"charge",charge),patch.object(lab.sim,"Camera",camera), \
            patch.object(paired_choice,"first_batch",bind), \
            patch.object(MaterialWork,"quote",monitor(MaterialWork.quote,audit)):
        r=lab.sim.trial((n,m,f,"ordinary","flexed"),None,table=lab.sim.parameters(80))
    if len(offers)>1 or r["actual_requests"]:
        raise ValueError("Invalid invocation")
    q=offers[0] if offers else {}
    if r["complete"]:
        if (not q or r["observed"]!=[list(g) for g,d,u,h in times] or len(times)+1!=r["calls"]
            or any(len(g) not in (1,4) for g,d,u,h in times if g[0].startswith("S"))
            or abs(6+sum(t[1] for t in times)-r["overlap"]-r["wait"]-r["cpu_hidden_ms"]/1000)>2e-5
            or (q["selected"]=="together")!=(r["width"]==4)
            or q.get("changed") and not all(q[k]["ok"] for k in ("proof","stream","reference"))):
            raise ValueError("Missing or substituted service")
    return dict(r,phase=name,arm=treatment,initial=q,clock_receipts=times,
                quotes=audit,limited=sum(q["window"] for q in audit))


def simulate(job):
    return execute(job,training_charge,intervention=job[-1])


def recovered():
    if (digest(DATA)!="7694460928214eb5ded6816de23ad9bd3443fc7b182f26478042adec0bc69908"
            or digest(HOME/"whole01-launcher.py")!="5f47f20eabce61fc10ca394c4604cd25d27a3f04c8107eb1b90c1accfa3e06d1"):
        raise ValueError("Changed original calibration")
    earlier,wall=sealed(DATA,list(tasks()),"c9524c754bfe1abb717aea3c2673ef6928d13aa5cef59d41ee18913dfa1d2771")
    if any((r["mask"]=="0000")!=r["complete"] or not r["complete"] and
           r.get("error")!="RecursionError" for r in earlier):
        raise ValueError("Unexplained prior failure")
    return earlier,wall


def repair_jobs():
    return (identity(r) for r in recovered()[0] if not r["complete"])


def costs(values):
    items=[]
    for x in values:
        if x["complete"] and x["initial"].get("program")!=x["arm"]:
            # A clock-limited plan retaining singletons is no service
            # observation of a four-image program, even if delivered.
            return method.Price.unknown(720.)
        v=x["elapsed"] if x["complete"] else 720.
        fail=float(not x["complete"])
        items.append(method.Price(v,v,fail,fail))
    return method.average(items)


@lru_cache(None)
def trained():
    base,old_wall=recovered() if DATA.exists() else ([],[])
    fixed,new_wall=sealed(FIXED,list(repair_jobs() if base else tasks()),signature())
    wall=old_wall+new_wall
    items=[r for r in base if r["complete"]]+fixed
    if Counter(map(identity,items))!=Counter(tasks()):
        raise ValueError("Lost or repeated training cell")
    keyed={(r["task"],r["mask"],r["phase"],r["arm"]):r for r in items}
    ticks,duties=histories()
    groups=defaultdict(list)
    for k,(b,_,__) in ticks.items():
        groups[b].append(k)
    profiles={}
    report=[]
    for n,work in sorted(duties.items()):
        signatures={r["initial"]["signature"] for r in items if r["task"]==n and r["initial"].get("signature")}
        if len(signatures)!=1:
            raise ValueError("Not the same visible public contract")
        tag,=signatures
        def query(mask,block,arm):
            return costs(keyed[n,mask,k,arm] for k in groups[block])
        paired=[(source,name,query(mask,name,"stream"),query(mask,name,"survey"))
                for source,mask in work.items() for name in groups]
        opt=lab.sim.parameters(80)[n][1]["flexed"].settings["policy"]
        fit=method.fit(tag,paired,minimum=opt["min_rows"],resamples=opt["resamples"])
        decision=method.vote(fit,tag,opt,instrument=method.INSTRUMENT)
        profiles[tag]=fit
        q=decision["scores"].get("survey",{})
        report.append(dict(task=n,layouts=len(work),distinct_releases=len(set(work.values())),
                    clock_layouts=len(groups),clock_pairs=len(ticks),positions=sum(v["task"]==n for v in items),
                    failures=sum(not v["complete"] for v in items if v["task"]==n),
                    mismatch=sum(v["initial"].get("program")!=v["arm"] for v in items if v["task"]==n),
                    selected=decision["selected"],bound=q.get("gain_s"),risk=q.get("risk_delta"),
                    stream=method.average(a for i,j,a,b in paired).lower,
                    survey=method.average(b for i,j,a,b in paired).upper))
    return profiles,report,wall


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--report",type=Path)
    a=p.parse_args()
    if a.report:
        _,table,speed=trained()
        for v in table:
            print(v["task"],v["selected"],v["bound"],v["risk"],round(v["stream"],2),round(v["survey"],2))
        save(a.report,"LEARNING",table)
        save(a.report,"RUNTIME",speed)
    else:
        run(FIXED,repair_jobs if DATA.exists() else tasks,simulate,signature,a.workers)
