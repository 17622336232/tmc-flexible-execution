"""Two identical stored services, then an actual behavior-tree decision.

No new inference. An unrecorded question or review is a stopping boundary.
The body is simulated; the retained timestamps are not a new completion time.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution,baselines,mobile_baselines
from research.flexed_v8.attachments import shown_ids
from scripts.flexed_v8_mixed_history import robot,sealed,read,lines,ROOT
from scripts.flexed_v8_field_protocol import controls,study
from scripts.flexed_v8_live_slots import sources,snapshots
from scripts.flexed_v8_material_ablation import BodyClock
from scripts.flexed_v8_mixed_results import save
from scripts.flexed_v8_stage_bank import layout_checks


class OutsideHistory(Exception):
    pass


def replay(mode):
    cfg=study(82)
    campaign=ROOT/cfg["id"]
    folder=campaign/"srdrone"
    layout_checks(campaign,cfg)
    calls=lines(robot(folder,"model_calls.jsonl"))
    grade=read(sealed(folder,"grade.json"))
    if len(calls)!=grade["sends"] or len(calls[1]["input"]["question_photos"])!=4:
        raise ValueError("Source execution changed")
    photos={}
    for job in calls[:2]:
        ids=shown_ids(job["input"])
        if len(ids)!=len(job["image_sha256"]):
            raise ValueError("Unbound attachment")
        for name,h in zip(ids,job["image_sha256"]):
            stamp=read(robot(folder,name+".json"))
            image=robot(folder,name+".jpg").read_bytes()
            if (stamp["sha256"]!=h or sha256(image).hexdigest()!=h
                    or stamp["received"]>job["dispatched_monotonic_seconds"] or stamp["key"] in photos):
                raise ValueError("Unverified photograph")
            photos[stamp["key"]]=image
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        path=Path(tmp)
        body=BodyClock(path,cfg["transfer"]["scene"])
        body.goals=deepcopy(lines(sealed(folder,"private/flight/flight.jsonl"))[0]["goals"])
        body.pixels=lambda k:photos[k]
        for mod in (mobile_execution,mobile_baselines,baselines):
            stack.enter_context(patch.object(mod,"monotonic",lambda:body.now))
        class Prefix:
            calls=0
            wall_seconds=0.
            request_budget=SimpleNamespace(limit=cfg["per_arm"])
            def request(self,prompt,data,images):
                if self.calls>=2:
                    raise OutsideHistory("review" if not images else "image")
                original=calls[self.calls]
                if (data["authorized_task"]!=cfg["instruction"]
                        or sha256(prompt.encode()).hexdigest()!=original["instructions_sha256"]
                        or [sha256(i["data"]).hexdigest() for i in images]!=original["image_sha256"]
                        or any(data.get(k)!=original["input"].get(k) for k in
                        ("current_image_id","records","question_photos"))
                        or shown_ids(data)!=shown_ids(original["input"])):
                    raise ValueError("Different task, image or question")
                self.calls+=1
                reply=deepcopy(original["output"])
                if self.calls==2 and mode=="uncertain":
                    reply["status"]+="S2 暂无法判断。"
                elif self.calls==2 and mode=="release":
                    reply["records"][0]["facts"]["blocked"]=False
                return reply
        model=Prefix()
        settings=controls(cfg)
        settings["policy"].update(verify_remaining=mode!="prior",verify_observation_claims=True)
        spec,h,_,_=sources(82,next(snapshots())[1],None)
        if spec!=cfg:
            raise ValueError("Changed first program")
        r=mobile_execution.RowRobot(body,h,settings,path)
        report={}
        try:
            report,_=mobile_execution.run(r,cfg["instruction"],path,lambda *a,**k:None,cfg["deadline"],
                     model=model,trace=Timeline(path/"timeline.jsonl"),method="srdrone",settings=settings,
                     started=body.now)
            outcome="delivery" if report.get("outcome")=="accepted" else "not-accepted"
        except OutsideHistory as err:
            outcome="needs-"+str(err)
        events=lines(path/"scheduler.jsonl")
        proof=[e for e in events if e["event"]=="verified-remaining-notice"]
        actual=report.get("records",[])
        if outcome=="delivery":
            by_id=lambda rows:{e["object_id"]:(e["facts"],e["evidence_image_id"]) for e in rows}
            if (mode!="checked" or len(proof)!=1 or proof[0]["remaining"] or len(actual)!=4
                    or by_id(actual)!=by_id(calls[1]["output"]["records"]) or body.active!="H"
                    or r.ledger.conflict or r.ledger.violations or r.ledger.outstanding):
                raise ValueError("False terminal result")
        if (mode=="checked")!=(outcome=="delivery") or model.calls!=2:
            raise ValueError("Did not exercise the resolution")
        return dict(mode=mode,issued=model.calls,observations=len(r.ledger.rows),
                    terminal_notice=len(proof),result=outcome,delivered=len(actual),
                    home_command=body.active=="H",archived_attempts=grade["sends"],original_strict=grade["strict"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    rows=[replay(mode) for mode in ("prior","checked","uncertain","release")]
    save(p.parse_args().prefix,"TREE",rows)
    print([(v["mode"],v["result"]) for v in rows])
