"""Estimate the conservative price of an observed serial slowdown before deployment."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from scripts import flexed_v8_template_bank as bank
from scripts import flexed_v8_recent_times as clock
from scripts.flexed_v8_template_bank import fit, past, method, train, prepared, run, sealed, digest

LOCK = "a39bc8dd0a02e9c01b3c37a02dbd8d9f5189ee7f6108e89e90414d0d7adb29d9"
TARGET = train.HOME/"serial-half01.jsonl"
original = fit.times


def signature():
    if digest(Path("docs/FLEXED_V8_RECENT_TIMES.md"))!=LOCK:
        raise ValueError("Changed temporal policy")
    return past.manifest([LOCK,bank.signature(),digest(Path(__file__)),
                          digest(Path(clock.__file__)),digest(bank.OUTPUT)])


@lru_cache(None)
def earlier():
    old, _ = sealed(fit.target(80),list(fit.tasks(80)),fit.sources(80))
    add, _ = sealed(bank.OUTPUT,list(bank.tasks()),bank.signature())
    result = {}
    for r in old+add:
        tag = r["initial"].get("signature")
        if not tag:
            raise ValueError("Unmatched old price source")
        phase = r["phase"].split("|")[-1]
        key = tag,r["task"],r["mask"],phase,r["arm"]
        if key in result:
            raise ValueError("Repeated training price")
        result[key] = r
    return result


def tasks():
    for tag,n,m,phase,arm in earlier():
        if arm=="stream" and phase.startswith("base/"):
            yield n,m,"0100" if n in train.lab.sim.CAMPUS else "",tag+"|"+phase,arm


def half(cut,stress,key,group,past_groups):
    if cut!=80 or stress!="base":
        raise ValueError("Wrong historical charge")
    d,w,_ = original(cut,stress,key,group,past_groups)
    if group[0].startswith("S"):
        if len(group)!=1 or d+fit.shifts.EXTRA/2>=48:
            raise ValueError("Unknown extra fee")
        return d+fit.shifts.EXTRA/2,w,1
    return d,w,0


def simulate(job):
    tag,phase = job[3].split("|")
    with patch.object(fit,"times",half):
        if tag in bank.pool()[0]:
            r = bank.simulate(job)
        else:
            r = fit.evaluate(80,job[:3]+(phase,job[-1]))
    if r["initial"].get("signature",tag)!=tag:
        raise ValueError("Different initial plan")
    return dict(r,phase=job[3])


@lru_cache(None)
def compiled():
    half_runs,time = sealed(TARGET,list(tasks()),signature())
    split = {}
    for r in half_runs:
        tag,name = r["phase"].split("|")
        if r["complete"]:
            bank.issued(r)
            for i,(g,d,w,h) in enumerate(r["clock_receipts"]):
                if (d,w,h)!=half(80,*name.split("/"),g,r["observed"][:i]):
                    raise ValueError("Half-price test changed")
        split[tag,r["task"],r["mask"],name.split("/")[1]] = r
    complete = earlier()
    old = bank.extended()[0]["group-slow"]
    clocks,work = past.training(80)
    limitation = clock.calibrate(clocks.values(),fit.shifts.EXTRA)
    blocks = defaultdict(list)
    for k,(b,_,_) in clocks.items():
        blocks[b].append(k)
    references = {k[0]:k[1] for k in split}
    items, report = [], []
    newest = past.manifest([signature(),old.observed,digest(TARGET)])
    for entry in old.items:
        tag = entry.profile.contract
        n = references[tag]
        opt = past.templates(80)[n][0][1]["flexed"].settings["policy"]
        def sample(m,c,charge):
            if charge=="half":
                return split[tag,n,m,c]
            if charge=="whole":
                return complete[tag,n,m,"single-slow/"+c,"stream"]
            return complete[tag,n,m,"group-slow/"+c,"survey"]
        def price(m,b,load):
            return train.costs(sample(m,c,load) for c in blocks[b])
        joint = []
        for duration in ("half","whole"):
            pairs = [(i,b,price(m,b,duration),price(m,b,"group")) for i,m in work[n].items() for b in blocks]
            trained = method.fit(tag,pairs,minimum=opt["min_rows"],resamples=opt["resamples"])
            # Maintain the duty/clock tag at the start of each stress group.
            joint.extend((name+"/"+duration,a,b) for name,a,b in trained.gains)
        estimate = replace(entry.profile,gains=tuple(joint))
        vote = method.vote(estimate, tag, opt, instrument=past.SENSOR)
        provenance = past.manifest([newest,entry.manifest.fitted,tag,entry.start])
        item = prepared.pack(entry.start,prepared.Manifest(newest,provenance,old.runtime),estimate)
        items.append(item)
        source = sample(next(iter(work[n].values())),next(iter(clocks)),"half")["prior_opening"]
        score = vote["scores"]["survey"]
        report.append(dict(task=n,source=source,layouts=len(work[n]),blocks=len(blocks),
                     old_high=limitation.previous_high,median=limitation.center,extra=limitation.minimum_change,
                     selected=vote["selected"],bound=score["gain_s"],risk=score["risk_delta"],
                     failed=sum(not v["complete"] for k,v in split.items() if k[0]==tag),
                     off=sum(v["initial"].get("program")!="stream" for k,v in split.items() if k[0]==tag)))
    return prepared.snapshot(items),report,time


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--report",type=Path)
    a = p.parse_args()
    if a.report:
        snapshot,rows,times = compiled()
        print(*[(r["task"],r["selected"],r["bound"],r["off"]) for r in rows],sep="\n")
        train.save(a.report,"FORECAST",rows)
        train.save(a.report,"FIT",times)
    else:
        run(TARGET,tasks,simulate,signature,a.workers)
