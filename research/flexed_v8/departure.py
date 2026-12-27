"""One command on an outstanding request, with a final observable-return check."""
from time import monotonic


def enabled(loop):
    return bool(loop.options.get("pause_shown") or loop.options.get("guarded_departure"))


class Pending:
    """Treat observable receipt as the boundary even while callbacks are running."""
    def __init__(self,loop,worker):
        self.loop=loop
        self.worker=worker

    def done(self):
        from .sweep_runtime import boundary
        return self.worker.done() or boundary(self.loop) is not None

    def __getattr__(self,key):
        return getattr(self.worker,key)


class Gate:
    def __init__(self,loop,task,proof,event,details):
        self.loop=loop
        self.task=task
        self.proof=proof or {}
        self.event=event
        self.details=details
        self.committed=None
        r=loop.robot
        self.grant=r.intent
        self.at=r.active()
        self.facts=r.ledger.facts
        self.offer=r.ledger.offer
        self.sends=loop.model.request_budget.limit-loop.model.calls

    def __call__(self):
        from .sweep_runtime import boundary
        r=self.loop.robot
        ledger=r.ledger
        fee=self.proof
        if "saved_camera" in fee:
            from .second_visit import active_camera
            if not active_camera(r,fee["saved_camera"]):
                return False
        if (self.committed is not None or self.task.done() or not r.fresh() or r.active()!=self.at
                or r.intent!=self.grant or self.facts!=ledger.facts or ledger.offer!=self.offer
                or ledger.violations or ledger.conflict
                or self.sends!=self.loop.model.request_budget.limit-self.loop.model.calls
                or (fee.get("motion") or 0)>=r.motion_limit-r.flight.motion
                or (fee.get("seconds") or 0)>=r.execution_deadline_monotonic-monotonic()):
            return False
        # No IO between reading this gate and issuing the command.
        t=monotonic()
        if (boundary(self.loop) is not None or self.task.done()
                or ("valid_until" in fee and not t<fee["valid_until"])):
            return False
        self.committed=t
        return True

    def issued(self):
        if self.event:
            self.loop.robot.log(self.event,_issued_at=self.committed,**self.details)


def launch(loop,task,command,*,proof=None,event=None,**details):
    """Return (launched, result). A rejected proposal cannot earn overlap."""
    r=loop.robot
    if not enabled(loop):
        if event:
            r.log(event,**details)
        return True,command()
    from .pair_transit import Superseded
    flight=r.flight
    if getattr(flight,"provisional_guard",None) is not None:
        raise RuntimeError("Nested pending action")
    gate=Gate(loop,task,proof,event,details)
    if event:
        r.log(event+"-intent",**details)
    try:
        if (task.done() or not r.fresh()):
            raise Superseded
        if getattr(flight,"gate_at_departure",False):
            flight.provisional_guard=gate
        else:
            # No pose-read or navigation thread in the local tape simulators.
            if not gate():
                raise Superseded
            gate.issued()
        value=command()
        return gate.committed is not None,value
    except Superseded:
        if event:
            r.log(event+"-withdrawn",**details)
        return False,None
    finally:
        flight.provisional_guard=None


def advance(loop,task,choice,data,prior,at,site,signal):
    """Share the same last gate for an ordinary visit and an inserted visit."""
    from .insert_ready import perform
    def action():
        if choice.get("inserted"):
            return perform(loop,task,choice,data,prior)
        try:
            arrival=loop.robot.move(site,single=True)
            loop.held=loop.robot.observe()
            if choice.get("proof",{}).get("retry_during_read"):
                # Same native move schema and *arrival* odometry as a
                # foreground move. Never report the later shutter pose.
                if not arrival or arrival.get("station")!=site:
                    raise RuntimeError("Unverified return-window arrival")
                return dict(choice,arrival_feedback=dict(ok=True,position=arrival["position"],
                                                         yaw=arrival["yaw"]))
            return choice
        except (ValueError,RuntimeError,TimeoutError) as exc:
            loop.robot.log("advance-failed",step=loop.step,error=type(exc).__name__)
            return None
    return launch(loop,task,action,proof=choice.get("proof"),event="advance",step=loop.step,site=site,
                  origin=at,selected=choice["selected"],sent=signal.sent_at)[1]
