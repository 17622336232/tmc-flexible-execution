"""A closed image library, not a fresh online flight or an oracle simulator.

Resolve services only by exact request, attachment order, photo hash, field
and prompt. Stop before any unavailable request. No strings or image digests
from these private objects are carried into report tables.
"""
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
from research.flexed_v8 import paired_choice
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.referee import read,lines
from research.flexed_v8.connection import SimulatedOpening
from research.flexed_v8.repaired_reference import canonical
from scripts.flexed_v8_profile_trials import tables,t,save,SITES
from scripts.flexed_v8_reader_profile import ROOT,profile,digest
from scripts.flexed_v8_integrated import root,execute,verified_exposures,agent,upstream,Unsupported
from scripts.flexed_v8_sensor_report import sealed
from scripts.flexed_v8_sensor_trial import audit
from scripts.flexed_v8_split_rehearsal import fixed
from scripts.flexed_v8_mixed_history import robot
from scripts.flexed_v8_terminal_window import Routes

ARMS=("flexed","fixed-four")


@lru_cache(None)
def library():
    profile()
    reg=read(ROOT/"registration.json")
    if len(audit(reg))!=len(reg["jobs"]):
        raise ValueError("Partial library")
    return reg["jobs"]


def first(n,config,method="flexed"):
    ep=root(n)/method
    reg=root(n)/"registration.json"
    original=read(reg)["config"]
    if (digest(reg)!=read(ep/"start.json")["registration"] or
           original["instruction"]!=config["instruction"] or
           original["transfer"]!=config["transfer"] or
           original["local_photography"]!=config["local_photography"]):
        raise ValueError("Changed public task or available camera")
    job=lines(robot(ep,"model_calls.jsonl"))[0]
    data=job["input"]
    pic=robot(ep,data["current_image_id"]+".jpg")
    if (job.get("error") or job["model"]!="gpt-6.1-terra" or job["reasoning_effort"]!="medium"
        or data.get("records") or data.get("question_photos") or data["geometry"]["station"]!="H"
        or job["image_sha256"]!=[digest(pic)] or job["output"].get("records")
        or method=="flexed" and not job["output"].get("work")
        or data["authorized_task"]!=config["instruction"]):
        raise ValueError("Not a verified H proposal")
    return job,pic.read_bytes()


def frames(n):
    """Restricted to pictures in real, previously sent measurements of this site."""
    ep=root(n)/"srdrone"
    photos={}
    for job in lines(robot(ep,"model_calls.jsonl")):
        data=job["input"]
        for question in data.get("question_photos",()):
            site,image=question["view"],question["image_id"]
            at=shown_ids(data).index(image)
            file=robot(ep,image+".jpg")
            meta=read(robot(ep,image+".json"))
            if (meta["key"]!=site or meta["received"]>job["dispatched_monotonic_seconds"]
                   or meta["sha256"]!=digest(file) or meta["sha256"]!=job["image_sha256"][at]):
                raise ValueError("Different flight measurement")
            photos.setdefault(site,file.read_bytes())
    return photos


def exact(job,prompt,data,images):
    if (sha256(prompt.encode()).hexdigest()!=job["instructions_sha256"] or
            canonical(job["input"])!=canonical(data) or
            [sha256(x["data"]).hexdigest() for x in images]!=job["image_sha256"] or
            any(not x["label"].startswith("HISTORICAL ") for x in images)):
        raise Unsupported("changed-packet")
    return deepcopy(job["output"])


class ClosedCamera:
    def __init__(self,n,body,config,method="flexed",binding=None):
        self.env=body
        self.request_budget=SimpleNamespace(limit=14)
        self.calls=0
        self.wall_seconds=0.
        self.dispatch_signal=None
        self.asked=[]
        self.packets=[]
        self.index=[]
        self.submissions={}
        self.starts={}
        self.ends={}
        self.immediate=()
        self.waiting=()
        self.pictures=frames(n)
        self.plan,self.pictures["H"]=first(n,config,method)
        self.resolve=exact if binding is None else binding
        self.widths=[]
        self.simulated_opening=SimulatedOpening(self.plan["connection_phase_seconds"]["tls"])
        self.known={}
        for i,v in enumerate(library()):
            if v["block"]!=n:
                continue
            source=tuple(q["question"]["view"] for q in v["items"])
            item,=lines(ROOT/("q%02d"%i)/"model_calls.jsonl")
            result=sealed(v,i)
            if (source in self.known or result["status"]!="complete" or result["extra"]
                    or [sha256(self.pictures[k]).hexdigest() for k in source]!=item["image_sha256"]):
                raise ValueError("Missing or ambiguous stored material")
            self.known[source]=(i,item)
        body.pixels=self.available

    def available(self,site):
        if site not in self.pictures:
            raise Unsupported("unobserved-camera-position-"+site)
        return self.pictures[site]

    def slot(self):
        if self.calls==1:
            job=self.plan
        else:
            self.waiting=tuple(getattr(self.dispatch_signal,"sites",()) or self.immediate)
            if self.waiting not in self.known:
                raise Unsupported("no-measured-request-"+"-".join(self.waiting))
            _,job=self.known[self.waiting]
        paid=sum(job["preparation_seconds"].values())
        duration=paid+job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"]
        up=paid+job["connection_phase_seconds"]["submitted"]
        if not 0<up<duration<=48:
            raise ValueError("Unknown write or completion")
        start=self.env.now
        self.submissions[self.calls]=up
        self.starts[self.calls]=start
        self.ends[self.calls]=start+duration
        self.wall_seconds+=duration
        self.env.spans.append((start,start+duration,"model",self.calls))
        return start+duration

    def write_elapsed(self):
        return self.submissions[self.calls]

    def request(self,prompt,data,images):
        qs=data.get("question_photos",())
        group=tuple(q["view"] for q in qs)
        if self.dispatch_signal is None:
            self.immediate=group
            self.calls+=1
            self.env.now=self.slot()
        if self.calls==1:
            if (group or len(images)!=1 or images[0]["data"]!=self.pictures["H"] or
                   self.plan["instructions_sha256"]!=sha256(prompt.encode()).hexdigest() or
                   data.get("records") or data["geometry"]["station"]!="H" or
                   data["authorized_task"]!=self.plan["input"]["authorized_task"]):
                raise Unsupported("different-opening")
            return deepcopy(self.plan["output"])
        if not group or group!=self.waiting or len(images)!=len(qs):
            raise ValueError("Different figures at issue and receipt")
        i,job=self.known[group]
        reply=self.resolve(job,prompt,data,images)
        self.widths.append(len(group))
        if i in self.index:
            raise Unsupported("repeated-service")
        for k,q,pic in zip(group,qs,images):
            token=q["image_id"]
            meta=read(self.env.root/(token+".json"))
            if meta["key"]!=k or meta["received"]>self.starts[self.calls] or pic["data"]!=self.available(k):
                raise ValueError("Different site or unobserved source")
            self.asked.append((k,token))
        self.index.append(i)
        self.packets.append(group)
        return reply

def run_case(n,arm,*,binding=None,material=True,movement=False,inspect=None):
    if n not in tables()[1] or arm not in ARMS:
        raise ValueError("Unplanned arm")
    cfg,menu,_,clocks,stops,_=tables()[0][83]
    m=menu["flexed" if material else "no-backup"]
    if movement:
        if not material:
            raise ValueError("No pending approach enabled")
        m=replace(m,settings=dict(m.settings,policy=dict(m.settings["policy"],movement_only=True)))
    device=Routes(clocks,"warehouse",stops)
    used=[]
    trace=[]
    def start(body):
        device.install(body)
        model=ClosedCamera(n,body,cfg,binding=binding)
        used.append(model)
        return model
    def configure(stack,r):
        log=r.log
        def record(kind,**kwargs):
            if kind in ("advance","receipt","selection"):
                trace.append(dict(kind=kind,**kwargs))
            return log(kind,**kwargs)
        stack.enter_context(patch.object(r,"log",record))
        if arm=="fixed-four":
            def control(p,f,s,c,o,v,*,delayed=False):
                return fixed("all-four",p,f,s,c,o,v)
            stack.enter_context(patch.object(paired_choice,"first_batch",control))
    def verify(env,camera,report,events):
        rows=report["records"]
        issued={r["object_id"]:r["evidence_image_id"] for r in rows}
        exposures=verified_exposures(env,issued,camera.asked)
        arrivals={r["call"]:r for r in events if r["event"]=="receipt"}
        consumed=[]
        for k,i in enumerate(camera.index,2):
            job=library()[i]
            recorded,=lines(ROOT/("q%02d"%i)/"model_calls.jsonl")
            sites={v["question"]["view"] for v in job["items"]}
            if (set(arrivals[k]["accepted"])!=sites or arrivals[k]["t"]<camera.ends[k]
                    or arrivals[k]["violations"] or arrivals[k]["conflict"]):
                raise ValueError("Unaccepted reading")
            consumed+=recorded["output"]["records"]
        early={e["exposure"] for e in events if e["event"]=="advance-photo" and
                    e.get("selected","").startswith("P")}
        original=rows if binding is None else binding.restore(rows)
        if (sorted(map(canonical,original))!=sorted(map(canonical,consumed)) or
                len(rows)!=len(exposures) or len(exposures)!=len(camera.asked)
                or camera.calls!=len(camera.index)+1 or device.open):
            raise ValueError("Changed field, missing proof or unclosed movement")
        if inspect:
            inspect(env,camera,events,exposures)
        return dict(adopted=len(early.intersection(exposures.values())),delivered=len(rows))
    result=dict(panel=n,arm=arm,supported=False,why="",elapsed_s=None,wait_s=None,travel_s=None,
                calls=None,shots=None,fields=None,adopted=None,compute_ms=None,clipped=None)
    try:
        with patch.object(agent,"SYSTEM",upstream().SYSTEM):
            q=execute(cfg,m.settings,m.history,start,verify,configure=configure)
        result.update(supported=True,elapsed_s=q["elapsed"],wait_s=q["wait"],travel_s=q["travel"],
              calls=q["calls"],shots=q["shots"],fields=q["delivered"],adopted=q["adopted"],
              compute_ms=q["cpu_ms"],clipped=q["clipped"])
    except Unsupported as exc:
        result.update(why=str(exc))
    cam,=used
    result.update(received=len(cam.index),asks=" ".join("-".join(k) for k in cam.packets),
      physical=" ".join(b for a,b in device.legs),early=" ".join(e["site"] for e in trace if e["kind"]=="advance"),
      unsupported=bool(device.stats["sparse"] or device.stats["fallbacks"]),actual_calls=0)
    return dict(public=result,receipts=cam.index)


def review(entries):
    """External grading only after all arms have stopped."""
    from scripts.flexed_v8_sensor_report import grade
    for item in entries:
        result=dict(item["public"])
        right=count=0
        for i in item["receipts"]:
            job=library()[i]
            right+=grade(job,sealed(job,i))
            count+=len(job["items"])
        delivered=result["supported"] and right==count==result["fields"] and not result["unsupported"]
        yield dict(result,checked=count,correct=right,source_delivery=delivered)


def run(path):
    with path.open("x") as stream:
        for n in tables()[1]:
            for a in ARMS:
                item=run_case(n,a)
                print(json.dumps(item,allow_nan=False),file=stream,flush=True)
    assessed=list(review(lines(path)))
    save(path.with_suffix(""),"CLOSED",assessed)
    for r in assessed:
        print(r["panel"],r["arm"],r["why"] or r["elapsed_s"],r["received"],r["source_delivery"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    run(p.parse_args().path)
