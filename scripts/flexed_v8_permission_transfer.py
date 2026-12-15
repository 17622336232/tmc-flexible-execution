"""Counterfactual admission at the decision boundary, no model transport.

Reconstruct the same pre-decision state from the real first response and
first shutter. No old grant authorizes a new service. All substituted
permissions are explicitly identified as controlled cases.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

from research.flexed_v8.commission import update,FilterSurvey
from research.flexed_v8.mobile import Costs,resolve_station
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit
from scripts.flexed_v8_row import public_controls
from scripts.flexed_v8_generalization import SOURCE_HASH
from scripts.flexed_v8_stage_history import SOURCE


def prelude(group):
    f=BASE/("row-cross%02d"%group)
    cfg=read(f/"registration.json")["config"]
    if (cfg["study"]!="development" or cfg["count"]!=4
            or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"):
        raise ValueError("Unexpected cohort")
    p=f/"flexed/private"
    first=lines(p/"robot/model_calls.jsonl")[0]
    b=first["input"]["scene_conditions"]
    data=first.get("output") or {}
    goal=resolve_station((data.get("action") or {}).get("goal"),b["service_poses"])
    history=read(cfg["history"])
    prices=Costs(b["service_poses"],dict(history,leg_span=cfg["policy"]["leg_span"]))
    first_open=None
    with (p/"flight/flight.jsonl").open() as stream:
        import json
        for line in stream:
            record=json.loads(line)
            k=record["event"]
            if k=="start":
                begin=record["t"]
            if k=="move_start" and first_open is None:
                if record["t"]<first["return_monotonic_seconds"] or record["key"]!=goal:
                    return cfg,None
                first_open=record["t"]
            if k=="move_end":
                if record["key"]!=goal or first_open is None:
                    return cfg,None
                motion=record["t"]-first_open
                prices.update("H",goal,motion)
            if k=="camera_start":
                shot=record["t"]
            if k=="camera_end":
                prices.update(record["key"],record["key"],0.,photo=record["t"]-shot)
                if record["key"]==goal:
                    path=p/"flight"/(record["name"]+".jpg")
                    if digest(path)!=record["sha256"]:
                        raise ValueError("Missing first exposure")
                    exposure=dict(key=goal,data=path.read_bytes(),sha256=record["sha256"],exposure=record["name"])
                    return cfg,(b,data,goal,prices,cfg["deadline"]-(record["t"]-begin),
                                cfg["motion_budget"]-motion,exposure)
                if record["key"]!="H":
                    return cfg,None
    return cfg,None


def describe(choice):
    c=choice.get("comparison",{})
    proof=choice.get("proof",{})
    return dict(checked=bool(proof.get("ok")),selected=choice.get("selected"),why=choice.get("why"),
                gain_s=choice.get("gain_s"),branches=proof.get("cases"),reserve_s=proof.get("seconds"),
                price_compared=c.get("supported",False),earlier_support=choice.get("ordered_layouts"))


def history(group,prices,terminal):
    """Cross-fit by entire layout, including all methods and calibration roles.

    These folds can include other, later layouts. They are post-hoc tests of
    the interface, not online predictions made at the earlier calendar date.
    """
    from scripts.flexed_v8_stage_history import BLOCKS
    from scripts.flexed_v8_plan_origin import OLD
    from scripts.flexed_v8_decision_clocks import TASKS
    if digest(SOURCE)!=SOURCE_HASH:
        raise ValueError("Unverified chronology")
    if terminal:
        key="row-cross%02d"%group
        if key in TASKS:
            raise ValueError("Leave the entire control calibration out")
        ids=[]
        for n in OLD:
            cfg=read(BASE/("row-cross%02d"%n)/"registration.json")["config"]
            if "read_clock_sha256" in cfg and cfg["transfer"].get("scope")=="all":
                ids.append(n)
        blocks=read(BASE/"plan-origin-01/timings.json")
        if len(ids)!=len(blocks):
            raise ValueError("Unmatched probe block")
        prices.prior.update(whole_surveys=read(BASE/"cross-survey-calibration-01/clocks.json"),
            decision_clocks=read(BASE/"survey-decision-clocks-01/clocks.json"),
            probe_blocks=[q for i,q in zip(ids,blocks) if i!=group])
        return dict(whole=len(prices.prior["probe_blocks"]),removed_probe=group in ids)
    measured=read(SOURCE)
    excluded=("previous%d"%BLOCKS.index(group)) if group in BLOCKS else None
    old=read(BASE/"cross-reading-01/clock-only.json")
    prices.prior.update(
        stage_controls=[r for r in measured["controls"] if r["group"]!=excluded],
        stage_clock=[r for r in measured["probes"] if r["block"]!=excluded],
        whole_surveys=[r for r in old if r["group"]!=("row-cross%02d"%group)])
    return dict(single=len(prices.prior["stage_controls"]),whole=len(prices.prior["whole_surveys"]),
                removed_control=bool(excluded),removed_whole=len(old)-len(prices.prior["whole_surveys"]))


def first_choice(group):
    from time import monotonic
    from unittest.mock import patch
    from research.flexed_v8 import mobile_execution as live
    from research.flexed_v8.continuation import authorize
    cfg,prefix=prelude(group)
    if not prefix:
        return dict(group=group,supported=False)
    b,data,goal,costs,remaining,motion,exposure=prefix
    if not isinstance(data.get("work"),dict) or not goal:
        return dict(group=group,supported=False)
    settings=dict(public_controls(cfg),separate_grants=True)
    sensor=settings["inspection"]
    terminal=isinstance(sensor,FilterSurvey)
    if terminal:
        settings["plan_access"]=True
    else:
        settings["inspection"]=replace(sensor,max_surveys=4)
    folded=history(group,costs,terminal)
    epoch=b["state_version"]
    def evaluate(answer,*,seconds=remaining,move=motion,sends=cfg["per_arm"]-1):
        log=[]
        flight=SimpleNamespace(epoch=epoch,goals=b["service_poses"],active=goal,until=monotonic()+seconds,
            motion=cfg["motion_budget"]-move,platform=SimpleNamespace(evidence_scene_epoch=lambda:epoch))
        robot=live.RowRobot(flight,costs.prior,settings,Path("."))
        robot.costs=deepcopy(costs)
        robot.log=lambda kind,**v:log.append(dict(v,event=kind))
        # Stop after the actual choice, before any platform interaction. The
        # public geometry boundary and later adoption are deliberately unscored.
        robot.single_leg=lambda k:False
        with patch.object(live,"upstream",return_value=SimpleNamespace(SYSTEM="")):
            loop=live.Loop(robot,Path("."),"flexed",settings)
        if terminal:
            robot.intent=update(robot,answer,goal,first=True)
        else:
            from research.flexed_v8.continuation import plan_references
            offer=plan_references(answer,robot.ledger.sites)
            robot.intent=robot.intent.update(robot.ledger.sites,offer,{},False,rule=sensor.rule)
        g=robot.intent
        robot.ledger.offer=g.order
        authorize(robot,answer,first=True)
        loop.held=(dict(exposure,epoch=epoch),{})
        loop.model=SimpleNamespace(calls=1,request_budget=SimpleNamespace(limit=1+sends))
        loop.step=1
        if g.order:
            loop.consider_survey()
        choice=next((r for r in log if r["event"]=="survey-choice"),None)
        parts=[r["decision"] for r in log if r["event"] in ("whole-declined","stage-declined")]
        if choice and choice.get("selected")=="combine":
            result=choice
        elif parts:
            result=parts[-1]
        else:
            result=choice or dict(selected="single",why="keep-explicit-each" if robot.stage_plan and
                        robot.stage_plan.mode=="each" else "no-authorization")
        return dict(order=bool(g.order),first_group=g.on_survey,finish=g.on_finish,
                    commissioned=bool(robot.camera_order or robot.stage_plan),
                    basis=robot.probe_basis or (robot.stage_plan.mode if robot.stage_plan else None),
                    comparison=describe(result))
    unchanged=evaluate(data)
    controlled={}
    base=deepcopy(data)
    w=base["work"]
    w.pop("basis",None)
    w.update(on_survey="group",on_finish="return_verified")
    if not terminal:
        w.update(after_survey=w["sweep"][::-1],on_owed="cancel")
    def change(**rev):
        return dict(base,work=dict(w,**rev))
    for mode in ("each","together","cancel"):
        controlled[mode]=evaluate(change(on_read=mode))
    candidate=change(on_read="together")
    controls={
        "no_group":evaluate(change(on_read="together",on_survey="cancel")),
        "no_finish":evaluate(change(on_read="together",on_finish="cancel")),
        "invalid":evaluate(change(on_read="probe",basis="together")),
        "withdrawn":evaluate(dict(candidate,work=None)),
        "low_time":evaluate(candidate,seconds=90.),
        "low_sends":evaluate(candidate,sends=1),
        "low_motion":evaluate(candidate,move=5.)}
    if not terminal:
        controls["no_tail"]=evaluate(change(on_read="together",after_survey=[]))
    for name,check in controls.items():
        if (name in ("invalid","withdrawn","no_group","no_finish","no_tail") and check["commissioned"]
             or name in ("no_group","withdrawn","low_sends","low_time","low_motion") and
                    check["comparison"]["selected"]=="combine"):
            raise ValueError("Inconsistent admission: "+name)
    return dict(group=group,supported=True,fold=folded,terminal=terminal,
                actual_width=sensor.max_surveys,original_wording=unchanged,
                substituted_cases=controlled,negative_controls=controls)


def run(ids):
    result=[]
    for n in ids:
        root=BASE/("row-cross%02d"%n)
        cfg=read(root/"registration.json")["config"]
        audit(root/"flexed",cfg)
        t=cfg["transfer"]
        if t.get("scope")=="one":
            sensor=public_controls(cfg)["inspection"]
            result.append(dict(group=n,supported=False,single_target=sensor.single_target,
                               reason="possible early stop, no assumed four-photo plan"))
        elif t.get("first_turn_filter") or t.get("mode")!="survey":
            result.append(first_choice(n))
        else:
            raise ValueError("Unexpected older contract")
    return dict(sends=0,new_scores=0,cases=result,
                scope="Observed entry state. Controlled projection only, no changed historical permission or grade.")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("groups",nargs="+",type=int)
    args=parser.parse_args()
    report=run(args.groups)
    write(args.out,report)
    print(len(report["cases"]),"positions reviewed without dispatch")
