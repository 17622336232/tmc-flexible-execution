"""Use a small camera only under its documented measurement contract.

Calibration only. Replaces neither online evidence nor the common original
instrument. Runs both complete programs on prior observations and records
all rows, including timers and failures. All access is local.
"""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from research.flexed_v8 import paired_support as support, scalar_read
from research.flexed_v8.inspection import Inspection
from scripts import flexed_v8_reader_profile as camera
from scripts import flexed_v8_role_support as role
from scripts import flexed_v8_catalog_fit as fit
from scripts.flexed_v8_catalog_fit import past,train,method,lab,issued,run,digest,sealed
from scripts.flexed_v8_offline_panel import TASKS

LOCK = "60113315effdd60ad6f07613a1ea31b86d65d353a3c13ada54bcb2401df28d0d"
OUT = train.HOME/"calibrated-packets01.jsonl"


def same_role(sensor, bank, min_rows):
    if not isinstance(sensor, Inspection) or getattr(sensor,"pair_sources",False):
        return ()
    key = scalar_read.shape(sensor,sensor.first)
    if key not in support.supported(bank,max(4,min_rows)):
        return ()
    panels = [b for b in bank["series"] if b["shape"]==key]
    if any(b["field"]!=sensor.first or tuple(b["order"])!=past.PREFIX for b in panels):
        raise ValueError("Wrong direction or instrument")
    return tuple(panels)


def calibration_points(sensor, block):
    a,b = block["each"][0],block["together"][0]
    if (a["values"]!=b["values"] or len(a["values"])!=4
            or not all(sensor.valid(sensor.first,x) for x in a["values"])):
        raise ValueError("Unpaired readings")
    released = sensor.released(past.PREFIX,dict(zip(past.PREFIX,a["values"])))
    mask = "".join("1" if k in released else "0" for k in past.PREFIX)
    return mask,tuple(a["values"]),tuple(zip(a["duration"],a["write_s"])),(b["duration"][0],b["write_s"][0])


@lru_cache(None)
def active():
    bank = camera.profile()
    templates = past.templates(80)
    inputs, sources, coverage = {},{},[]
    for n in TASKS:
        cfg = past.source.study(n)
        sensor = past.source.controls(cfg)["inspection"]
        panels = same_role(sensor,bank,4)
        coverage.append(dict(task=n,field=sensor.name("S1"),layouts=len(panels),
                             eligible=bool(panels and n in templates)))
        if not panels or n not in templates:
            continue
        body,signal,previous,proof = templates[n]
        v = body[1]["flexed"]
        o = v.settings["policy"]
        options = dict(o,scalar_shapes=support.supported(bank, o["min_rows"]))
        if (o["min_rows"]<4 or not o["scalar_camera"] or o["margin"]<.25
            or o["compute_ms"]>40 or previous>80 or sensor != v.settings["inspection"]):
            raise ValueError("Another camera or decision rule")
        entry = replace(v,history=dict(v.history,scalar_bank=bank),
                        settings=dict(v.settings,policy=options))
        inputs[n]=((cfg,{"flexed":entry},*body[2:]),signal,previous,proof)
        for p in panels:
            key = p["block"]
            if (n,key) in sources:
                raise ValueError("Repeated measurement source")
            sources[n,key] = calibration_points(sensor,p)
    return inputs,sources,coverage


def jobs():
    for i,((n,name),(mask,*_)) in enumerate(active()[1].items()):
        for j in range(2):
            yield n,mask,"","base/"+name,method.ARMS[(i+j)%2]


def signature():
    if digest(Path("docs/FLEXED_V8_CAMERA_OPTIONS.md")) != LOCK:
        raise ValueError("Changed camera protocol")
    return past.manifest([LOCK,fit.software(),camera.profile()["source"],digest(Path(__file__)),
                          digest(Path(camera.__file__)),digest(Path(role.__file__)),
                          [(k,v) for k,v in active()[1].items()],
                          [(k,v[2],v[3]) for k,v in active()[0].items()]])


def charge(cut,stress,key,group,previous, *, n):
    if cut!=80 or stress!="base":
        raise ValueError("Foreign calibration")
    if all(x.startswith("D") for x in group):
        return train.original_charge(n,"ordinary",group,previous)
    _,_,single,joint = active()[1][n,key]
    offset = sum(x.startswith("S") for earlier in previous for x in earlier)
    if len(group) not in (1,4) or tuple(group)!=past.PREFIX[offset:offset+len(group)]:
        raise ValueError("Unpaired service")
    t,u = single[offset] if len(group)==1 else joint
    return t,u,0


def evaluate(job):
    n,mask,_,phase,_ = job
    data,sources,_ = active()
    name = phase.split("/")[1]
    m,readings,_,_ = sources[n,name]
    if mask!=m:
        raise ValueError("Foreign readings")
    exposures = []
    class Projection(lab.sim.Camera):
        def observation(self,site):
            if site in past.PREFIX:
                return {self.schema.first:readings[past.PREFIX.index(site)]}
            return super().observation(site)

        def request(self,prompt,packet,images):
            photos = packet.get("question_photos",())
            if photos and any(v["view"] in past.PREFIX for v in photos):
                if ("instrument" not in packet or any(x["field"]!=self.schema.first for x in photos)):
                    raise ValueError("Ordinary request received a projected price")
                exposures.append([v["view"] for v in photos])
            return super().request(prompt,packet,images)
    with patch.object(past,"templates",lambda cut:data),patch.object(lab.sim,"Camera",Projection), \
            patch.object(fit,"times",lambda *args:charge(*args,n=n)):
        r = fit.evaluate(80,job)
    return dict(r,scalar_firsts=exposures)


def findings():
    rows,wall = sealed(OUT,list(jobs()),signature())
    history,_,coverage = active()
    by = defaultdict(dict)
    for item in rows:
        n = item["task"]
        if item["complete"]:
            issued(item)
            groups = [v for v in item["observed"] if v[0].startswith("S")]
            if (item["scalar_firsts"]!=groups or sum(map(len,groups))!=4 or
                    not item["reviewed"] or item["legs"][-1]!="H"):
                raise ValueError("Missed scalar request")
        by[n,item["phase"].split("/")[1]][item["arm"]]=item
    estimates, complete = defaultdict(dict), defaultdict(set)
    evidence, contracts = [],defaultdict(set)
    for (n,source),v in sorted(by.items()):
        assigned = all(r["complete"] and r["initial"].get("program")==a for a,r in v.items())
        if assigned:
            complete[n].add(source)
            for r in v.values():
                contracts[n].add((r["initial"]["signature"],r["initial"]["price_key"]))
        costs = tuple(train.costs([v[a]]) for a in method.ARMS)
        estimates[n][source] = costs
        a,b = costs
        evidence.append(dict(task=n,source=source,assigned=assigned,stream_s=a.lower,
                             survey_s=b.upper,raw_gain_s=a.lower-b.upper,
                             stream_calls=v["stream"].get("calls"),survey_calls=v["survey"].get("calls"),
                             risk_upper=b.failure_high-a.failure_low))
    decisions=[]
    for n,body in history.items():
        opt=body[0][1]["flexed"].settings["policy"]
        report=dict(task=n,layouts=len(estimates[n]),valid=len(complete[n]),mean_gain_s=None,
                    minimum_gain_s=None,risk_delta=None,program="stream",reason="unsupported")
        if len(contracts[n])==1:
            tag,_=next(iter(contracts[n]))
            joint=role.paired_profile(tag,estimates[n],complete[n],opt)
            if joint:
                q=method.vote(joint.profile(),tag,opt,instrument=method.INSTRUMENT)
                cost=q["scores"]["survey"]
                report.update(mean_gain_s=mean(a.lower-b.upper for a,b in estimates[n].values()),
                              minimum_gain_s=cost["gain_s"],risk_delta=cost["risk_delta"],
                              program=q["selected"],reason=q["why"])
        decisions.append(report)
    return dict(COVERAGE=coverage,PAIRS=evidence,OPTIONS=decisions,TIME=wall)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    run(OUT,jobs,evaluate,signature,args.workers)
    findings_now = findings()
    if args.out:
        for section,values in findings_now.items():
            train.save(args.out,section,values)
    print(*findings_now["OPTIONS"],sep="\n")
