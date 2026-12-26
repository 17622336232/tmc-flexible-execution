"""Causal checks with exactly sourced images, grouped replies and a measured clock.

Everything here is a *conditional replay*, not a fresh inference. Require the
same ordinary offer, physical camera source, field order, accepted facts, and
model return. Retain changes in question location, image role or read order
as unsupported. Action history, full view history, poses and clocks may vary
in a fixed-reading simulation. This does not establish identical model
inputs. Never split a group to serve a singleton or invent an unobserved leg.
"""
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch
from argparse import ArgumentParser
from pathlib import Path
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.mobile_baselines import read_instruction
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_joint_protocol import ARM,GROUPS,BASE,study
from scripts.flexed_v8_stage_bank import BANK,input_scope
from scripts.flexed_v8_material_ablation import run,agent
from scripts.flexed_v8_stage_control import prior
from scripts.flexed_v8_same_material import Measured,Unsupported,pixels,seconds,verified_run
from scripts.flexed_v8_material_protocol import controls
from scripts.flexed_v8_cohort_report import save_table


def facts(data):
    rows=data.get("records",())
    result={v["object_id"]:v["facts"] for v in rows}
    if len(result)!=len(rows):
        raise Unsupported("ambiguous-fact")
    return result


def content(root,call,question):
    data=call["input"]
    ids=shown_ids(data)
    key=question["image_id"]
    if ids.count(key)!=1:
        raise ValueError("Duplicate image reference")
    j=ids.index(key)
    raw=read(root/(key+".json"))
    picture=(root/(key+".jpg")).read_bytes()
    if (raw["image_id"]!=key or raw["key"]!=question["view"]
            or raw["received"]>call["dispatched_monotonic_seconds"]
            or not sha256(picture).hexdigest()==raw["sha256"]==call["image_sha256"][j]):
        raise ValueError("Image provenance changed")
    return picture


class Transcript:
    measured=True
    def __init__(self,n,*,specification=study,capabilities=controls):
        self.cfg=cfg=specification(n)
        self.schema=capabilities(cfg)["inspection"]
        self.clock=Measured(cfg)
        self.root,records=verified_run(cfg,"flexed")
        self.records=records
        if not records or not (records[0].get("output") or {}).get("work"):
            raise Unsupported("no-initial-offer")
        if any(job.get("error") for job in records):
            raise Unsupported("failed-service")
        self.goals=lines(self.root.parent/"flight/flight.jsonl")[0]["goals"]
        self.first=pixels(self.root,records[0],"H")
        self.material={"H":self.first}
        self.values={}
        receipt={e["call"]:e for e in lines(self.root/"scheduler.jsonl") if e["event"]=="receipt"}
        for i,job in enumerate(records[1:],2):
            questions=job["input"].get("question_photos",())
            if not questions:
                raise Unsupported("ordinary-follow-up")
            if job["instructions_sha256"]!=sha256(read_instruction(self.schema).encode()).hexdigest():
                raise Unsupported("different-instrument")
            if input_scope(job["input"])!="instrument" or job["input"]["authorized_task"]!=cfg["instruction"]:
                raise Unsupported("different-task-shape")
            if (shown_ids(job["input"])!=[q["image_id"] for q in questions] or
                    len(job["image_sha256"])!=len(questions)):
                raise ValueError("Attachment order")
            returned=job["output"].get("records") or []
            if len(returned)!=len(questions):
                raise Unsupported("partial-reply")
            for q in questions:
                site=q["view"]
                if site in self.material:
                    raise Unsupported("repeated-question")
                rows=[v for v in returned if v["object_id"]==site and v["evidence_image_id"]==q["image_id"]]
                if (len(rows)!=1 or site not in receipt[i]["accepted"] or q["field"]!=self.schema.name(site)
                        or receipt[i].get("conflict") or receipt[i].get("violations")):
                    raise Unsupported("unverified-response")
                self.material[site]=content(self.root,job,q)
                self.values[site]=rows[0]["facts"]
            setup=job.get("connection_phase_seconds",{}).get("submitted")
            if setup is None or not 0<=setup<seconds(job):
                raise Unsupported("unknown-write")

    def __call__(self,body):
        return Player(self,body)


class Player:
    def __init__(self,tape,body):
        self.tape=tape
        self.env=body
        body.goals=deepcopy(tape.goals)
        body.action_clock=tape.clock
        body.pixels=self.pixels
        self.request_budget=SimpleNamespace(limit=14)
        self.calls=0
        self.wall_seconds=0.
        self.dispatch_signal=None
        self.asked=[]
        self.submissions={}
        self.starts={}

    def pixels(self,k):
        if k in self.tape.material:
            return self.tape.material[k]
        if k in self.tape.clock.frames:
            # A measured exposure can support a local-only action. It never
            # grants an observation service for a new image or field.
            return self.tape.clock.frames[k].read_bytes()
        raise Unsupported("no-image")

    def slot(self):
        if self.calls>len(self.tape.records):
            raise Unsupported("extra-question")
        job=self.tape.records[self.calls-1]
        delay=seconds(job)
        t=self.starts[self.calls]=self.env.now
        self.wall_seconds+=delay
        self.env.spans.append((t,t+delay,"model",self.calls))
        self.submissions[self.calls]=job.get("connection_phase_seconds",{}).get("submitted")
        return t+delay

    def write_elapsed(self):
        return self.submissions[self.calls]

    def request(self,prompt,data,images):
        if self.dispatch_signal is None:
            self.calls+=1
            self.env.now=self.slot()
        job=self.tape.records[self.calls-1]
        if sha256(prompt.encode()).hexdigest()!=job["instructions_sha256"]:
            raise Unsupported("different-system-prompt")
        source=job["input"]
        if data["authorized_task"]!=source["authorized_task"] or facts(data)!=facts(source):
            raise Unsupported("different-visible-state")
        if self.calls==1:
            if len(images)!=1 or images[0]["data"]!=self.tape.first:
                raise Unsupported("different-entry")
            return deepcopy(job["output"])
        actual=data.get("question_photos",())
        old=source["question_photos"]
        roles=lambda qs:[(q["view"],q["object_id"],q["field"]) for q in qs]
        if roles(actual)!=roles(old) or input_scope(data)!="instrument":
            raise Unsupported("changed-question")
        if (len(images)!=len(actual) or shown_ids(data)!=[q["image_id"] for q in actual]
                or data["geometry"]["station"]!=source["geometry"]["station"]):
            raise Unsupported("changed-attachment-role")
        rename={}
        for q,origin,pic in zip(actual,old,images):
            k,i=q["view"],q["image_id"]
            if (source.get("current_image_id")==origin["image_id"])!=(data.get("current_image_id")==i):
                raise Unsupported("changed-current-photo")
            if (pic["data"]!=self.tape.material[k] or read(self.env.root/(i+".json"))["received"]>self.starts[self.calls]):
                raise ValueError("Unobserved image")
            self.asked.append((k,i))
            rename[origin["image_id"]]=i
        answer=deepcopy(job["output"])
        for row in answer["records"]:
            row["evidence_image_id"]=rename[row["evidence_image_id"]]
        return answer

    def required(self,delivered,submitted):
        if self.calls!=len(self.tape.records) or set(delivered)!=set(self.tape.values):
            raise Unsupported("changed-required-services")
        if facts(dict(records=submitted))!=self.tape.values:
            raise ValueError("Different observed facts")
        return set(delivered)


def once(n,tape,mode,*,history=None,changes=None,watch=None):
    from experiments.flexible_execution.adapters.original_controller import upstream
    # Restore the actual native initial instructions in the simulation double.
    trace=[]
    with patch.object(agent,"SYSTEM",upstream().SYSTEM):
        result=run(n,(),0.,mode,prior(n,read(BANK)) if history is None else history,recording=tape,examine=trace.extend,
                   extras=dict(disable_grouping=False,**(changes or {})))
    if any(e.get("why")=="calculation-limit" for e in trace):
        raise Unsupported("compute-budget")
    if watch:
        watch(trace)
    full=result["elapsed"]+.001*result["cpu_ms"]
    return dict(elapsed_s=result["elapsed"],wait_s=result["wait"],movement_s=result["travel"],
                adopted_delegation=True,cpu_ms=result["cpu_ms"],with_checks_s=round(full,6),
                P=result["P"],G=result["G"],deferred=result["delayed"],calls=result["calls"])


def block(n):
    variants=("full","no-P","no-G","no-delay","wait")
    tape=None
    best=None
    for arm in variants:
        row=dict(group=n,arm=arm,status="unsupported",reason="",elapsed_s="",wait_s="",
                 movement_s="",adopted_delegation=False,cpu_ms="",with_checks_s="",P="",G="",
                 deferred="",calls="",gain_s="",including_checks_s="")
        try:
            if tape is None:
                tape=Transcript(n)
            r=once(n,tape,arm)
            if arm=="full":
                best=r
            if best:
                row.update(r,status="complete",gain_s=round(r["elapsed_s"]-best["elapsed_s"],6),
                           including_checks_s=round(r["with_checks_s"]-best["with_checks_s"],6))
            else:
                row.update(reason="unsupported-reference")
        except Unsupported as exc:
            row.update(reason=str(exc))
        yield row


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("--groups",nargs="+",type=int,default=GROUPS,choices=GROUPS)
    arg.add_argument("--table",type=Path)
    opt=arg.parse_args()
    data=[]
    for n in opt.groups:
        for r in block(n):
            data.append(r)
            print(n,r["arm"],r["reason"] or r["gain_s"],r["with_checks_s"])
    if opt.table:
        save_table(opt.table,data)
