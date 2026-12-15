"""Regression replay for an interrupted behavior tree, with no network model.

The two historical calls remain part of the original failed attempt. The
counterfactual verifies the receive → decision → submit interface only.
It can neither certify a simulated home leg nor assign it elapsed seconds.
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
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_same_material import verified_run
from scripts.flexed_v8_material_ablation import BodyClock
from scripts.flexed_v8_material_protocol import trial,controls
from scripts.flexed_v8_material_report import record


class MissingFollowUp(Exception):
    pass


def replay(*,force_review=False):
    """force_review adds a conflicting caveat solely as a negative control."""
    n=64
    cfg=trial(n)
    deployed=record(n,"srdrone","forecast-01")
    if deployed["passed"] or deployed["dispatched"]!=2 or "ValueError" not in deployed["errors"]:
        raise ValueError("Wrong interrupted trace")
    recorded,calls=verified_run(cfg,"srdrone")
    photos={}
    for q in calls:
        for pic,h in zip(shown_ids(q["input"]),q["image_sha256"]):
            frame=read(recorded/(pic+".json"))
            photo=(recorded/(pic+".jpg")).read_bytes()
            if sha256(photo).hexdigest()!=h or h!=frame["sha256"]:
                raise ValueError("Different input pixels")
            photos[frame["key"]]=photo
    with TemporaryDirectory() as tmp,ExitStack() as stack:
        p=Path(tmp)
        env=BodyClock(p,cfg["transfer"]["scene"])
        env.goals=deepcopy(lines(recorded.parent/"flight/flight.jsonl")[0]["goals"])
        env.pixels=lambda k:photos[k]
        for mod in (mobile_execution,mobile_baselines,baselines):
            stack.enter_context(patch.object(mod,"monotonic",lambda:env.now))
        observed=[]
        class Replay:
            calls=0
            wall_seconds=0.
            request_budget=SimpleNamespace(limit=cfg["per_arm"])
            def request(self,prompt,data,images):
                if self.calls>=len(calls):
                    if (images or data.get("task")!=cfg["instruction"] or "evaluation" not in data):
                        raise ValueError("Unobserved visual call")
                    observed.append("text-review")
                    raise MissingFollowUp
                q=calls[self.calls]
                if (data["authorized_task"]!=cfg["instruction"]
                        or q["instructions_sha256"]!=sha256(prompt.encode()).hexdigest()
                        or q["image_sha256"]!=[sha256(x["data"]).hexdigest() for x in images]
                        or shown_ids(data)!=shown_ids(q["input"])
                        or data.get("question_photos")!=q["input"].get("question_photos")
                        or data.get("records")!=q["input"].get("records")):
                    raise ValueError("Changed contract, question or attachment")
                self.calls+=1
                result=deepcopy(q["output"])
                if force_review and self.calls==2:
                    result["uncertain"]=True
                return result
        sim=Replay()
        setup=controls(cfg)
        robot=mobile_execution.RowRobot(env,read(cfg["history"]),setup,p)
        report={}
        try:
            report,_=mobile_execution.run(robot,cfg["instruction"],p,lambda *a,**k:None,cfg["deadline"],
                     model=sim,trace=Timeline(p/"timeline.jsonl"),method="srdrone",settings=setup,started=env.now)
            result="submitted" if report.get("outcome")=="accepted" else "unresolved"
        except MissingFollowUp:
            result="review-contract-reached"
        except ValueError as e:
            if str(e)!="Changed user or camera authority":
                raise
            result="text-contract-failure"
        issued=[r["object_id"] for r in report.get("records",())]
        if result=="submitted" and (robot.ledger.outstanding or set(issued)!=set(robot.ledger.sites)
                or robot.ledger.conflict or robot.ledger.violations or env.active!="H"
                or sim.calls!=len(calls) or observed):
            raise ValueError("Bypassed obligations")
        return dict(adversarial=force_review,outcome=result,observations=len(robot.ledger.rows),
                    stored_replies=sim.calls,report_rows=len(issued),reached_home_command=env.active=="H",
                    text_only=len(observed),model_messages=0)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("file",type=Path)
    a=parser.parse_args()
    rows=[replay(force_review=flag) for flag in (False,True)]
    write(a.file,rows)
    print(rows)
