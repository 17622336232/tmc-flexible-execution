"""No new service calls. Guard the first 81–87 deployments with full controls.

The synthetic stimulus is not an observation of any new scene. Verify
the old held envelopes only on actual identical photos and report the
missing matches. The private camera records stay outside the repository.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from copy import deepcopy
from research.flexed_v8.referee import lines,read
from research.flexed_v8.confirm_read import pending,exact,differences
from research.flexed_v8.scalar_read import validated
from scripts.flexed_v8_field_protocol import (GROUPS,SOURCES,BASE,ARM,PRIVATE,study,controls,old,
                                              reconcile_prior)
from scripts.flexed_v8_stage_control import StageCamera,PHASES,prior
from scripts.flexed_v8_program_control import entry,BANK,masks
from scripts.flexed_v8_scalar_control import Camera,DUOS
from scripts.flexed_v8_body_history import Calendar,archive
from scripts.flexed_v8_material_ablation import run
from scripts.flexed_v8_material_protocol import controls as past
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_same_material import verified_run,seconds


def cases():
    reg=read(PRIVATE/"registration.json")
    for n,arm in product(SOURCES,ARM):
        cfg=old(n)
        sensor=past(cfg)["inspection"]
        root,jobs=verified_run(cfg,arm)
        used=False
        events=lines(root/"scheduler.jsonl")
        for i,c in enumerate(jobs,1):
            qs=c["input"].get("question_photos")
            result=c.get("output") or {}
            if not qs or set(result)=={"records"} or c.get("error"):
                continue
            shown={q["image_id"]:read(root/(q["image_id"]+".json")) for q in qs}
            if c["image_sha256"]!=[f["sha256"] for f in shown.values()]:
                raise ValueError("Unattached photo")
            token=pending(sensor,qs,result,shown,i)
            receipt,=[e for e in events if e["event"]=="receipt" and e["call"]==i]
            stale=any(v["event"]=="clarify-existing" and v["call"]<=i for v in events)
            eligible=bool(token) and not (receipt["accepted"] or used or stale)
            row=dict(group=n,arm=arm,call=i,width=len(qs),status_shape=bool(token),
                     old_accepted=len(receipt["accepted"]),first_opportunity=eligible,paired=False,
                     observed_agreement=False,second_s="")
            if eligible:
                used=True
                for j,job in enumerate(reg["jobs"]):
                    if job["block"]!=n or [x["digest"] for x in job["items"]]!=c["image_sha256"]:
                        continue
                    s,=lines(PRIVATE/("q%02d"%j)/"model_calls.jsonl")
                    q=s["input"]["question_photos"]
                    # The calibration call was later, in a separate session.
                    # Do not represent it as the original next reservation.
                    if (s["image_sha256"]!=c["image_sha256"] or q!=qs or
                            not exact(token,q,shown,i+1) or row["paired"]):
                        raise ValueError("Changed camera job")
                    found=validated(sensor,q,s["output"])
                    row.update(paired=True,observed_agreement=differences(token,q,found)==set(),
                               second_s=round(seconds(s),6))
            yield row


class Reader(Camera):
    def __init__(self,*args,proposal,incident,**kw):
        super().__init__(*args,**kw)
        self.proposal=proposal
        self.incident=incident
        self.issue=None

    def request(self,prompt,data,images):
        if self.calls==0 and not self.dispatch_signal:
            self.calls=1
            self.env.now=self.slot()
            return deepcopy(self.proposal)
        if "instrument" in data:
            from scripts.flexed_v8_sensor_projection import packet
            if not self.issue or (prompt,data)!=packet(self.schema,self.issue[0]) or self.dispatch_signal:
                raise ValueError("Escaped confirmation")
            # This is a new simulated service slot on the identical images.
            original,photos,result=self.issue
            if [p["data"] for p in images]!=photos:
                raise ValueError("Changed bytes")
            self.calls+=1
            from types import SimpleNamespace
            self.dispatch_signal=SimpleNamespace(width=len(photos))
            try:
                self.env.now=self.slot()
            finally:
                self.dispatch_signal=None
            for q in original:
                self.accepted[q["view"]]=self.env.now
                self.returned[q["view"]]=self.env.now
            return result
        result=super().request(prompt,data,images)
        if self.incident and self.issue is None:
            if getattr(self.schema,"pair_sources",False):
                raise ValueError("Unregistered scalar test")
            self.issue=(data["question_photos"],[p["data"] for p in images],deepcopy(result))
            for q in data["question_photos"]:
                del self.accepted[q["view"]]
            return dict(result,status="incomplete")
        return result


def one(n,mask,incident,profile,clocks,h):
    cfg=study(n)
    schema=controls(cfg)["inspection"]
    old_n=SOURCES[GROUPS.index(n)]
    offer=entry(old_n,"flexed")
    if getattr(schema,"single_target",False):
        # A controlled offer for this public target, no prior memory or
        # claim of a spontaneous response on the prospective mission.
        offer.pop("reason",None)
        offer.pop("memory",None)
        offer["work"]["keep_if"]={"asset_id":schema.target}
    trace=[]
    models=[]
    def record(body):
        Calendar(clocks,cfg["transfer"]["scene"]).install(body)
        m=Reader(body,schema,mask,PHASES[profile],duo=DUOS[profile],proposal=offer,incident=incident)
        models.append(m)
        return m
    out=run(n,mask,PHASES[profile][0],"full",h,recording=record,examine=trace.extend,
            extras={"disable_grouping":False})
    attempts=[x for x in trace if x["event"]=="clarify-existing"]
    corrections=[x for x in trace if x["event"]=="status-confirmation"]
    if len(attempts)!=int(incident) or len(corrections)!=len(attempts):
        raise ValueError("Wrong clarification count")
    if incident:
        k=corrections[0]["call"]
        sent=attempts[0]
        receipt={v["call"]:v for v in trace if v["event"]=="receipt"}
        if (k!=sent["previous"]+1 or k!=sent["call"] or corrections[0]["outcome"]!="consistent"
                or receipt[k-1]["accepted"] or receipt[k]["accepted"]!=sent["views"]
                or receipt[k]["source_ids"]!=sent["sources"] or receipt[k]["t"]<=receipt[k-1]["t"]):
            raise ValueError("Premature or unsourced grant")
    return dict(group=n,profile=profile,status=incident,mask=out["case"],calls=out["calls"],
                active=out["P"]+out["G"],first_width=models[0].widths[0],
                body_wait_s=out["elapsed"],repair=len(corrections),expired=out["expired"])


def grid():
    history=read(BANK)
    clocks=list(archive())
    for n in GROUPS:
        source=SOURCES[GROUPS.index(n)]
        h=prior(source,history)
        flags=(False,) if getattr(controls(study(n))["inspection"],"pair_sources",False) else (False,True)
        # Exercise all zero/positive patterns, ties, short searches, actual
        # non-overlap and synchronous full-packet confirmation.
        for mask,incident,profile in product(masks(source),flags,("ordinary","no-window")):
            try:
                yield one(n,mask,incident,profile,clocks,h)
            except Exception as exc:
                raise RuntimeError((n,mask,incident,profile)) from exc


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--table",type=Path)
    p.add_argument("--simulate",type=Path)
    a=p.parse_args()
    print("Prior calls",reconcile_prior())
    result=list(cases())
    print(*result,sep="\n")
    if a.table:
        save_table(a.table,result)
    if a.simulate:
        import json
        with a.simulate.open("x") as out:
            for r in grid():
                print(json.dumps(r),file=out,flush=True)
        observations=lines(a.simulate)
        print(Counter((v["group"],v["status"]) for v in observations),
              sum(v["repair"] for v in observations),sum(v["expired"] for v in observations))
