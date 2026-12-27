"""Read sealed reports only. No part is a new scientific trial or a robot job."""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean
from scripts.flexed_v8_profile_binding import cfg
from scripts.flexed_v8_profile_actions import PREVIOUS,observations
from scripts.flexed_v8_profile_binding import compare,root,lines,read,digest,save,FIRST
from scripts.flexed_v8_profile_trials import jobs,identity,LABELS,FOCUS
from scripts.flexed_v8_integrated_report import compare as overview

CLOCK="0ac33b73ef47663d712c2126907bded20c021e3f33992ffd782f5ec751c963c4"


def verify(rootdir):
    grid=rootdir/"clocks01.jsonl"
    runs=rootdir/"match01.jsonl"
    if (digest(grid)!=CLOCK or digest(rootdir/"reply01.jsonl")!=FIRST or digest(runs)!=PREVIOUS):
        raise ValueError("Unverified results")
    copies=compare(lines(runs))
    for r in copies:
        if r["supported"] and not r["complete_report"]:
            raise ValueError("Unverified complete run")
    save(runs.with_suffix(""),"BINDING",copies)
    observations(runs,rootdir/"movement02.jsonl")
    rows=lines(grid)
    if ([identity(v) for v in rows]!=list(jobs()) or len(rows)!=1368 or
        len(set(identity(v) for v in rows))!=len(rows)):
        raise ValueError("Changed support")
    for x in rows:
        if (not x["complete"] or not x["reviewed"] or x["verified_camera"]+1!=x["calls"]
             or x["actual_requests"] or x["missing"] or x["thin"] or x.get("clipped",0)
             or x["travel"]>240. or x["calls"]>14 or x["elapsed"]>720 or x["legs"][-1]!="H"
             or x["verified_camera"]!=len(x["observed"])):
            raise ValueError("Changed service, support or terminal status")
        if x["arm"] in LABELS[:2]:
            if (x["width"]!=(1 if x["arm"]=="flexed" else 4)
                  or x["width"]==4 and not x["measurement"]["proof"]):
                raise ValueError("Changed first response")
            for v in x["decisions_live"]:
                i=v["step"]-2
                if (v["selected"]!="W" and not v["proven"] or v["group"]!=x["observed"][i] or
                    set(v["seen"])!={k for g in x["observed"][:i] for k in g}):
                    raise ValueError("Unreleased observation")
    return rows


def sensitivity(rows):
    by=defaultdict(dict)
    for v in rows:
        if v["tape"]:
            by[v["task"],v["tape"]][v["arm"]]=v
    if len(by)!=12:
        raise ValueError("Incomplete conditional history")
    for (_,t),r in by.items():
        if not set(LABELS[:-1])<=set(r):
            raise ValueError("Missing same-archive program")
        r.setdefault("reverse-typefly",r["typefly"])
    for n in (0,*FOCUS):
        for j in (0,59,62,68,76):
            pairs=[r for (key,tag),r in by.items() if (not n or n==key) and (not j or j==tag)]
            for a in LABELS:
                cells=[d[a] for d in pairs]
                def avg(k):
                    return mean(v[k] for v in cells)
                yield dict(task=n,clock_panel=j,arm=a,positions=len(cells),elapsed_s=avg("elapsed"),
                     wait_s=avg("wait"),motion_s=avg("travel"),questions=avg("calls"),
                     delta_s=mean(d[a]["elapsed"]-d["flexed"]["elapsed"] for d in pairs),
                     groups=sum(len(v["observed"][0])>1 for v in cells),
                     recurrent=sum(any(q.startswith("D") and r["legs"].count(q)>1 for q in r["legs"])
                           for r in cells))


def originals():
    from scripts.flexed_v8_stage_bank import layout_checks,ARM
    for n in (59,62,68,76):
        layout_checks(root(n),cfg(n))
        for name in ARM:
            d=root(n)/name
            seals=read(d/"digests.json")
            if any(digest(d/key)!=seals[key] for key in ("grade.json","result.json","private/robot/model_calls.jsonl")):
                raise ValueError("Changed natural task")
            grade=read(d/"grade.json")
            jobs=lines(d/"private/robot/model_calls.jsonl")
            start=jobs[0]
            seconds=start["return_monotonic_seconds"]-start["dispatched_monotonic_seconds"]
            if (len(jobs)!=grade["sends"] or any(q["reasoning_effort"]!="medium" or
                 q["model"]!="gpt-6.1-terra" for q in jobs)):
                raise ValueError("Changed actual settings")
            yield dict(panel=n,method=name,opening_s=seconds,**{k:grade[k] for k in
                        ("strict","elapsed_s","restricted_s","wait_s","sends","movement_s","shots")})


def inspect_profiles(folder):
    with (folder/"before01_PROFILE.csv").open() as a,(folder/"after02_PROFILE.csv").open() as b:
        x,y=map(lambda f:list(DictReader(f)),(a,b))
    key=lambda v:tuple(v[k] for k in ("task","history_cut","test","requested"))
    if (len(x)!=40 or list(map(key,x))!=list(map(key,y))
               or len(set(map(key,x)))!=40):
        raise ValueError("Incorrect intervention set")
    linked=defaultdict(set)
    for before,after in zip(x,y):
        active=after["compact"]=="True"
        if (before["observed"]!="0" or after["observed"]!="0" or
             not active and before!=after or after["panels"]!=after["matching"]):
            raise ValueError("Unexpected camera switch or leak")
        if active:
            linked[after["task"]].add(tuple(after[k] for k in
                         ("matching","paired","width","reason","gain_s","risk","proof")))
        yield dict(task=after["task"],cutoff=after["history_cut"],test=after["test"],
             requested=after["requested"],projected=active,field=after["field"],
             prior_records=before["panels"],prior_compatible=before["matching"],
             current_records=after["matching"],before=before["width"],after=after["width"],
             before_gain_s=before["gain_s"],after_gain_s=after["gain_s"],reason=after["reason"],
             complete_pairs=after["paired"],proof=after["proof"])
    if set(map(int,linked))!=set(FOCUS) or any(len(u)!=1 for u in linked.values()):
        raise ValueError("Influence from an irrelevant record or TLS")


def summarize(folder,prefix):
    data=verify(folder)
    report=list(overview([v for v in data if not v["tape"]],modes=LABELS[:4],treatments=LABELS[:2]))
    for name,rows in (("SUMMARY",report),("SERVICE",sensitivity(data)),
                ("NATURAL",originals()),("READER",inspect_profiles(folder))):
        save(prefix,name,rows)
    for q in report:
        if q["clock"]=="all" and q["weight"]=="design" and not q["task"]:
            print(q["arm"],round(q["total_s"],4),q["delivered"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("prefix",type=Path)
    a=p.parse_args()
    summarize(a.folder,a.prefix)
