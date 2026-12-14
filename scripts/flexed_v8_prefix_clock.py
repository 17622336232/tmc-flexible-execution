"""Offline exact-tape controls with elapsed resources charged at each release.

Never send a question. Accept a replay only with an identical prompt,
attachments, non-clock input, action log, report and adequate actual slack.
Negatives stop at the first changed input, photo, action or budget cut.
No speed estimate for a changed sequence.
"""
from argparse import ArgumentParser
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import BASE,audit
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_loop_contrast import replay
from contextlib import contextmanager
from scripts.flexed_v8_loop_contrast import Recorded,control
from unittest.mock import patch
from time import monotonic

@contextmanager
def elapsed_prefix():
    """Charge consumed movement, dispatch and returned events in order.

    Never read the next answer's elapsed time while it is still pending.
    The local deadline only shrinks, including across overlapping work.
    """
    ask=Recorded.request
    class Metered(control.RowRobot):
        @control.RowRobot.execution_deadline_monotonic.getter
        def execution_deadline_monotonic(self):
            flight=self.flight
            now=monotonic()
            t=flight.trace[flight.step-1]["t"] if flight.step else flight.flight[0]["t"]
            tape=flight.account
            if tape.calls:
                t=max(t,tape.tape[tape.calls-1]["dispatched_monotonic_seconds"])
            t=max(t,getattr(tape,"closed_at",0.))
            clipped=now+(flight.flight[0]["until"]-t)-getattr(tape,"paid_delay",0.)
            self._end=min(self._end,clipped)
            return self._end
        def move(self,goal,*,single=False):
            # If the requested pose was reached during a pending pair, the
            # actual command gets a second public odometry sample at rest.
            # Supply only that measured observation AFTER the same command.
            k=self.resolve(goal)
            already=k==self.active()
            result=super().move(goal,single=single)
            tape=self.flight.account
            if (not already or single or not k.startswith("D") or not 0<tape.calls<len(tape.tape)):
                return result
            last=tape.tape[tape.calls-1]
            sent=(last["output"] or {}).get("action",{})
            if (not last["input"].get("pending_details") or sent.get("type")!="move"
                    or sent.get("goal")!=goal):
                return result
            archived=tape.tape[tape.calls]["input"].get("recent_actions") or []
            if not archived or archived[-1]["action"]!=sent:
                return result
            sample=archived[-1].get("feedback") or {}
            if set(sample)!={"ok","position","yaw"} or sample["ok"] is not True:
                return result
            from research.flexed_v8.mobile import distance
            from research.flexed_v8.mobile_referee import close
            pose=dict(sample["position"],yaw=sample["yaw"])
            if (not close(pose,self.flight.goals[k]) or distance(sample["position"],result["position"])>.005
                    or abs(result["yaw"]-sample["yaw"])>.005):
                raise ValueError("Unsupported paired odometry difference")
            return dict(result,position=sample["position"],yaw=sample["yaw"])
    def job(model,*args,**kwargs):
        reply=ask(model,*args,**kwargs)
        model.closed_at=model.tape[model.calls-1]["return_monotonic_seconds"]
        return reply
    with patch.object(control,"RowRobot",Metered),patch.object(Recorded,"request",job):
        yield


def branch(ep,mode="unchanged",*,charge=True,settings=None):
    reg=read(ep.parent/"registration.json")
    cfg=reg["config"]
    checked=audit(ep,cfg)
    if not checked["passed"] or ep.name not in ("fixed-separate","flexed","without-history","without-approach","prior-pricing"):
        raise ValueError("Need a sealed and fully delivered scheduling trajectory")
    prior=Path(cfg["history"])
    if digest(prior)!=reg["files"][str(prior)]:
        raise ValueError("History changed")
    h=read(prior)
    if any(str(ep.parent)+"/" in v for v in h["sources"]):
        raise ValueError("Current layout cannot be used as a prior")
    if mode not in ("unchanged","fixed-fewest","fixed-separate","flexed"):
        raise ValueError("Unsupported branch")
    expected=[(v["step"],v.get("site") or v.get("via"))
              for v in lines(ep/"private/robot/scheduler.jsonl")
              if v["event"] in ("advance","advance-followup","transit-start","packet-stage-start","id-leg-start","common-route-start")]
    if mode=="unchanged" and ep.name=="prior-pricing":
        mode="flexed"
        settings=dict(settings or {},service_envelope=False,three_service=False)
    if mode=="unchanged" and ep.name=="without-approach":
        mode="flexed"
        settings=dict(settings or {},measured_approach=False)
    if mode=="unchanged" and ep.name=="fixed-separate":
        mode="fixed-separate"
    if settings:
        cfg=dict(cfg,policy=dict(cfg["policy"],**settings))
    if charge:
        with elapsed_prefix():
            x=replay(ep,cfg,h,mode)
    else:
        x=replay(ep,cfg,h,mode)
    if x["supported"] and x["advances"]!=expected:
        x.update(supported=False,reason="Motion while waiting changed")
    checks=x["balances"]
    if x["supported"] and (not checks or any(
            v["slack_s"]<=cfg["policy"]["compute_ms"]/1000. or v["available_sends"]<0
            or v["available_motion"]<=0 for v in checks)):
        x.update(supported=False,reason="Insufficient reserve at actual decision time")
    x.update(original=ep.name,seal=digest(ep/"digests.json"),elapsed_debited=charge,
             policy_changes=settings or {},recorded_group=ep.parent.name)
    return x


def baseline(root):
    names=("flexed","fixed-separate","without-history")
    data=[]
    for name in names:
        for debit in (False,True):
            data.append(branch(root/name,charge=debit))
    return dict(rows=data,source=digest(Path(__file__)),
                scope="First mismatch is final. The reference reply cannot be reused across changed requests. "
                "A successful row verifies a path, not a new model call or new mission time.")


if __name__=="__main__":
    arg=ArgumentParser()
    arg.add_argument("group")
    arg.add_argument("--out",type=Path,required=True)
    args=arg.parse_args()
    result=baseline(BASE/args.group)
    write(args.out,result)
    for row in result["rows"]:
        print(row["original"],row["elapsed_debited"],row["supported"],row.get("reason","delivered"))
