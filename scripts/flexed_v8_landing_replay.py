"""Use the same real postponed work and clock boundary until first divergence.

Methods differ only in the optional choice after the third reply. Stop
before reading a different image. Mechanics can be compared independently
using the sealed factorial. No model client in this module.
"""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import landed_order, mobile_execution as control
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_choice_points import available
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_double_reads import clocks
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_rejoin_chain import OnPath,Recorded
from scripts.flexed_v8_return_factorial import ROOT,measurement

POLICIES=("suggested","nearest","home-last","previous","paired","no-credit","risk")


def compare(ep,cfg,h,case,bound):
    if case not in POLICIES:
        raise ValueError("Unknown intervention")
    tape=Recorded(ep,cfg)
    opt=dict(cfg["policy"],price_future_order=True,pair_read_clocks=case!="previous")
    if case=="no-credit":
        opt.update(split_transit=False)
    if case=="risk":
        opt.update(ordering_extra_risk=.0001)
    options=dict(policy=opt,motion_budget=cfg["motion_budget"])
    which="flexed" if case in ("previous","paired","no-credit","risk") else case
    original=landed_order.choose
    attempts=[]
    class Diverged(Exception):
        pass
    class PathOnly(OnPath):
        def move(self,k,*,single=False,waypoint=None):
            if self.account.calls==3 and k.startswith("D") and k!=bound["suggested"]:
                if not single or self.active!=bound["actual_at"]:
                    raise ValueError("Changed before the matched commitment")
                # No information from the other trajectory is consumed.
                # This is the point of commitment, not a new arrival.
                raise Diverged(k)
            super().move(k,single=single,waypoint=waypoint)
            if not k.startswith("D") or self.account.calls>=len(self.account.tape):
                return
            # The ordinary actuator resamples odometry between finishing
            # a move and starting the next shutter. Only after consuming
            # the same flight leg, supply that logged numeric observation.
            # Do not relax matching of the subsequent actual request.
            from research.flexed_v8.mobile import distance
            from research.flexed_v8.mobile_referee import close
            data=self.account.tape[self.account.calls]["input"]
            old=data["last_tool_feedback"]
            if set(old)=={"ok","position","yaw"} and data["geometry"]["station"]==k:
                pose=dict(old["position"],yaw=old["yaw"])
                if (not close(pose,self.goals[k]) or distance(pose,self.pose)>.005
                       or distance(pose,data["geometry"]["position"])>.005
                       or abs(pose["yaw"]-self.pose["yaw"])>.005):
                    raise ValueError("Arrival odometry diverged")
                self.pose=pose
    def compare_at(s,goal,goals,history,policy,mode):
        if (mode!=ep.name or goal!=bound["suggested"] or s.at!=bound["actual_at"]
                or s.sends!=bound["observed"]["sends_left"] or len(attempts)):
            raise ValueError("Different commitment")
        verified=replace(s,remaining=bound["observed"]["seconds_left"],
                         motion_left=bound["observed"]["motion_left"])
        before=monotonic()
        decision=original(verified,goal,goals,history,policy,which)
        attempts.append(dict(decision,local_s=monotonic()-before))
        return decision
    with TemporaryDirectory() as name,patch.object(landed_order,"choose",compare_at):
        root=Path(name)
        vehicle=PathOnly(tape,root/"flight",None)
        robot=control.RowRobot(vehicle,dict(h,leg_span=opt["leg_span"]),options,root)
        # Observations only. Do not treat CPU replay timing as history.
        robot.costs.update=lambda *a,**kw:None
        common=dict(policy=case,same_report=False,different_move=None)
        try:
            report,stats=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
                 model=tape,trace=Timeline(root/"timeline.jsonl"),method=ep.name,settings=options,started=monotonic())
            if (report!=read(tape.check("result.json"))["report"] or tape.calls!=len(tape.tape)
                 or stats["calls"]!=tape.calls or vehicle.active!="H" or robot.ledger.outstanding
                 or vehicle.step!=len(vehicle.trace) or not robot.ledger.permits("H")):
                raise ValueError("Changed continuation")
            common.update(same_report=True)
        except Diverged as change:
            if (tape.calls!=3 or not attempts or str(change)!=attempts[0]["selected"]
                    or not robot.ledger.permits(str(change)) or vehicle.active!=bound["actual_at"]):
                raise ValueError("Unexpected fork")
            common.update(different_move=str(change))
        if len(attempts)!=1 or robot.ledger.conflict or robot.ledger.violations:
            raise ValueError("Unverified choice")
        return dict(common,answer=attempts[0],calls=tape.calls,positions=tape.reached,
                    photos=len(vehicle.frames),prefix=vehicle.route)


def study(history):
    group=BASE/"row-dev17"
    registered=read(group/"registration.json")
    cfg=registered["config"]
    ep=group/"without-history"
    old=Path(cfg["history"])
    h=read(history)
    if (digest(old)!=registered["files"][str(old)] or clocks(old)!=h
          or any("row-dev17/" in k or "row-d17-" in k for k in h["sources"])):
        raise ValueError("Input evidence overlaps the test cut")
    observed=available(ep)
    if (observed["reason"]!="authorized" or not observed["same_grant"]
          or observed["actual_at"]!="S4" or observed["suggested"]!="D3" or observed["call"]!=3):
        raise ValueError("No matching decision")
    rows=[compare(ep,cfg,h,k,observed) for k in POLICIES]
    # Attach measured outcomes after all selections. No simulation or
    # labels are available to the planner during choice.
    reg=read(ROOT/"registration.json")
    motion=read(ROOT/"summary.json")
    if motion["registration"]!=digest(ROOT/"registration.json"):
        raise ValueError("Motion evidence changed")
    for k,v in motion["rows"].items():
        if measurement(ROOT/k,reg,k)!=v:
            raise ValueError("Changed measured outcome")
    for r in rows:
        k="proposal-across" if not r["different_move"] else "reverse-across"
        r["matched_time_s"]=motion["rows"][k]["suffix"]
    return dict(rows=rows,original=observed,used=0,
        versions={str(k):digest(k) for k in (Path(__file__),Path(landed_order.__file__),
          Path("research/flexed_v8/paired_return.py"),old,history,ep/"digests.json",ROOT/"summary.json")},
        scope="Conditional on a previous action taken by the fixed policy. Local replay only. "
              "No future alternative image or answer supplied. Matched times in a separate motion assay.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("history",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error("Use a new output")
    result=study(a.history)
    write(a.out,result)
    for v in result["rows"]:
        decision=v["answer"]
        print(v["policy"],decision["selected"],decision["why"],v["calls"],v["same_report"],
            v["matched_time_s"],1000*decision["local_s"])
