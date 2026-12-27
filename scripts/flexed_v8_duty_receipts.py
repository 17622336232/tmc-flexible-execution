"""Rebind authentic camera receipts in the common execution loop, without sending.

Only original pictures, task, launch state and the recorded response are
used. No referee result or downstream request enters the receiver.
"""
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from research.flexed_v8 import mobile_execution
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.mobile_baselines import read_instruction
from research.flexed_v8.repaired_reference import canonical,signature
from scripts.flexed_v8_notice_history import (FULL,ARM,ROOT,robot,read,lines,digest,GROUPS,original,
                                             controls,layout_checks,save)
from scripts.flexed_v8_mixed_history import sealed

LOCK="8568e63f4c0ce6e862174a970e7503e1edda36fbc1c369ca453f77e1b708e82d"
NEGATIVES=("withdraw","revised","retired","expired","disagree","gone","old",
           "other-offer","unknown","omit","command","false-target","mismatched","duplicate")


def select(groups=FULL):
    if digest(Path("docs/FLEXED_V8_DUTY_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed receiver protocol")
    for n in groups:
        path=ROOT/("row-cross%02d"%n)
        cfg=read(path/"registration.json")["config"]
        for arm in ARM:
            folder=path/arm
            jobs=lines(robot(folder,"model_calls.jsonl"))
            for j,job in enumerate(jobs,1):
                data=job["input"]
                qs=data.get("question_photos")
                if not qs or len(qs)!=4:
                    continue
                state="eligible"
                if job.get("error"):
                    state="service-error"
                elif j!=2 or data.get("records"):
                    state="later-service"
                elif not cfg.get("execution_scope"):
                    state="no-delegated-scope"
                elif not cfg.get("separate_outstanding"):
                    state="older-receiver"
                else:
                    settings=(controls if n in GROUPS else original)(cfg)
                    if not settings["policy"].get("typed_camera"):
                        state="other-role"
                    elif job["instructions_sha256"]!=signature(settings["inspection"]):
                        raise ValueError("Camera mismatch")
                    else:
                        layout_checks(path,cfg)
                item=dict(task=n,arm=arm,service=j,status=state,
                          attachment="current" if data.get("current_image_id") else "stored")
                yield item,(folder,settings,job) if state=="eligible" else None


def capture(folder,settings,job):
    data=job["input"]
    t,end=job["dispatched_monotonic_seconds"],job["return_monotonic_seconds"]
    if (not 0<=job["connection_phase_seconds"]["submitted"]<end-t<=48.
            or job["model"]!="gpt-6.1-terra" or job["reasoning_effort"]!="medium"):
        raise ValueError("Different service or invalid clock")
    frames={}
    for path in (folder/"private/flight").glob("onboard_*.json"):
        frame=read(sealed(folder,"private/flight/"+path.name))
        if frame["received"]<=end:
            frames[path.stem]=frame
    images=[]
    for name,photo in zip(shown_ids(data),job["image_sha256"]):
        meta=read(robot(folder,name+".json"))
        raw=robot(folder,name+".jpg").read_bytes()
        origin=frames[meta["exposure"]]
        if (digest(sealed(folder,"private/flight/"+meta["exposure"]+".jpg"))!=photo
                or sha256(raw).hexdigest()!=photo or meta["sha256"]!=photo
                or meta["received"]>t or any(meta[k]!=origin[k] for k in
                       ("key","epoch","received","camera_begin","sha256"))):
            raise ValueError("Changed camera source or timing")
        images.append(dict(data=raw))
    if len(images)!=4 or len(job["image_sha256"])!=4:
        raise ValueError("Missing image")
    goals=lines(sealed(folder,"private/flight/flight.jsonl"))[0]["goals"]
    return folder,settings,job,images,frames,goals


def run(data,enable=True,mutation=None):
    folder,settings,job,images,frames,goals=data
    before=job["dispatched_monotonic_seconds"]
    after=job["return_monotonic_seconds"]
    clock=[before]
    epoch,={x["epoch"] for x in frames.values()}
    s=deepcopy(settings)
    # This is a sealed main-camera call. Never load a navigation optimizer
    # or use another detail-reading instrument to stand in for it.
    s["policy"].update(confirm_status=True,verify_remaining=True,prove_duties=enable,
                       strict_search_history=False,scalar_camera=False)
    body=SimpleNamespace(epoch=epoch,until=before+500,goals=goals,
        platform=SimpleNamespace(evidence_scene_epoch=lambda:epoch),motion=0,
        frames={k:v for k,v in frames.items() if v["received"]<=before})
    subject=mobile_execution.RowRobot(body,dict(legs=[],photos=[]),s,folder/"private/robot")
    events=[]
    subject.log=lambda event,**v:events.append(dict(event=event,**v))
    closed={}
    def request(prompt,payload,attached):
        if (sha256(prompt.encode()).hexdigest()!=job["instructions_sha256"]
                or canonical(payload)!=canonical(job["input"]) or attached is not images):
            raise ValueError("Not the stored sensor packet")
        if model.calls!=1:
            raise ValueError("Unrecorded request")
        model.calls+=1
        answer=deepcopy(job["output"])
        clock[0]=after
        body.frames.update(frames)
        book=subject.ledger
        if mutation=="withdraw":
            subject.timing_scope=None
        elif mutation=="revised":
            subject.timing_scope=replace(subject.timing_scope,combine=False)
        elif mutation=="retired":
            subject.ledger.offer=tuple(reversed(subject.ledger.sites))
        elif mutation=="expired":
            subject._end=after
        elif mutation=="disagree":
            book.conflict.add("S1")
        elif mutation=="gone":
            body.frames.clear()
        elif mutation=="old":
            body.platform.evidence_scene_epoch=lambda:"expired"
        elif mutation=="other-offer":
            subject.ledger.offer=tuple(reversed(subject.ledger.sites))
        if mutation in ("revised","other-offer"):
            needed=["D"+r["object_id"][1:] for r in answer["records"]
                    if s["inspection"].matches(r["facts"][s["inspection"].first])]
            answer=dict(records=answer["records"],pending=needed+["H"])
        elif mutation=="unknown":
            answer.update(uncertain=True)
        elif mutation=="omit":
            answer=dict(records=answer["records"],pending=["H"])
        elif mutation=="command":
            answer.update(stop=True)
        elif mutation=="false-target":
            answer["未完成"]=str(answer.get("未完成","")).replace("D3","D2").replace("D4","D1")
        elif mutation=="mismatched":
            answer["records"][0]["evidence_image_id"]=answer["records"][1]["evidence_image_id"]
        elif mutation=="duplicate":
            answer["records"].append(deepcopy(answer["records"][0]))
        closed["watch"]=perf_counter()
        return answer
    model=SimpleNamespace(request=request,calls=1)
    with patch.object(mobile_execution,"monotonic",lambda:clock[0]):
        subject.bind(model)
        result=model.request(read_instruction(s["inspection"]),deepcopy(job["input"]),images)
        ms=1000*(perf_counter()-closed["watch"])
    b=subject.ledger
    good=subject.packet_ok==(2,True)
    notice=[v for v in events if v["event"]=="verified-remaining-notice"]
    if good and (len(b.rows)!=4 or canonical(b.rows)!=canonical({
            v["object_id"]:v for v in job["output"]["records"]})):
        raise ValueError("Data changed in transit")
    return dict(passed=good,rows=len(b.rows),admitted=len(b.released),
              remaining=" ".join(sorted(k.name for k in b.outstanding)),home=b.permits("H"),
              notice=notice[0]["form"] if notice else "",ms=ms,
              repairable=result=={"records":[]},withdrawn=any(
                  e["event"]=="withdrawn-camera-receipt" for e in events))


def audit():
    summary=[]
    stress=[]
    for item,src in select():
        row=dict(item,previous=None,accepted=None,previous_rows=None,rows=None,remaining="",home=None,
                 evidence="",cpu_ms=None,original_service=None)
        if src:
            blob=capture(*src)
            a,b=run(blob,False),run(blob)
            job=src[-1]
            row.update(previous=a["passed"],accepted=b["passed"],previous_rows=a["rows"],rows=b["rows"],
                       remaining=b["remaining"],home=b["home"],evidence=b["notice"],cpu_ms=b["ms"],
                       original_service=job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"])
            if b["notice"]=="conditions":
                for what in NEGATIVES:
                    r=run(blob,mutation=what)
                    stress.append(dict(task=item["task"],arm=item["arm"],change=what,**r))
        summary.append(row)
    return summary,stress


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    a=p.parse_args()
    totals,neg=audit()
    save(a.prefix,"CASES",totals)
    if neg:
        save(a.prefix,"NEGATIVES",neg)
    bad=[k["change"] for k in neg if k["passed"] or k["rows"] or k["admitted"] or k["home"]]
    print("total",len(totals),"examined",sum(r["accepted"] is not None for r in totals),
          "changed",sum(r["accepted"]!=r["previous"] for r in totals),"tests",len(neg),"unexpected",bad)
    if bad:
        raise ValueError("Hold further projections")
