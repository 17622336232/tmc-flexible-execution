"""Pair the CPU realization of identical simulator decisions.

Never loaded by a natural-task runner. Scope is one task and one platform
tape, within a single process. A calculation that timed out the first time
remains a timeout wherever that same state occurs. This neither shares an
action nor an answer. Recheck launch eligibility and actual execution in
every counterfactual. The full measured computation is charged to each arm.
"""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from unittest.mock import patch
from pathlib import Path

from research.flexed_v8 import material_execution as controller
from scripts.flexed_v8_material_ablation import BodyClock


class ClockBook:
    def __init__(self,n,phase):
        self.group=n
        self.phase=phase
        self.prices={}
        self.seen=Counter()
        self.histories={}
        self.original=controller.MaterialWork.quote

    def inputs(self,w,known,frame,signal,stored,site,variant):
        """No simulator phase duration, future receipt, deadline of the worker,
        simulated sensor's truth vector or evaluator scores are available.
        """
        r=w.robot
        flight=r.flight
        if (type(flight) is not BodyClock or not w.valid() or not signal.is_set()
                or flight.epoch!="controlled" or w.loop.method!="flexed" or w.historical or stored and
                flight.active!=stored[-1] or flight.now!=controller.monotonic()):
            raise ValueError("Only fresh, private, local singleton simulations may reuse a decision time")
        c=r.costs
        if c not in self.histories:
            # The prior belongs to this robot object. No per-task mutable
            # feedback enters the prior after the robot has been created.
            self.histories[c]=sha256(json.dumps(c.prior,sort_keys=True,allow_nan=False).encode()).digest()
        if (known!=r.ledger.facts or len(w.group)!=1
                or signal.sites!=w.group or signal.width!=1):
            raise ValueError("Changed public observations")
        action=variant if w.group==(site,) else "current"
        return (self.group,self.phase,self.histories[c],action,
                repr((w.plan,w.delayed,w.group,w.question_order,w.bound_task,r.timing_scope,
                      r.epoch,r.used_clarification,w.completed_primary,w.loop.options,
                      w.loop.step,frame,w.frame(pending=True),known,w.book.rows,stored,flight.active,
                      tuple(k for k in flight.goals if k!="H" and r.may_capture(k)),flight.goals,
                      signal.sent_at,signal.written_at,flight.now,flight.motion,
                      tuple((k,v["key"],v["received"],v["sha256"]) for k,v in flight.frames.items()),
                      c.legs[c.initial_legs:],c.home[-1:],c.fresh_front,c.previous_legs,c.shots)))

    @contextmanager
    def apply(self,site,variant):
        summary=Counter()
        def lookup(w,known,frame,signal,stored=()):
            if w.historical:
                # No transfer across different dispatch origins.
                summary["separate"]+=1
                return self.original(w,known,frame,signal,stored)
            key=self.inputs(w,known,frame,signal,stored,site,variant)
            if key not in self.prices:
                q=self.original(w,known,frame,signal,stored)
                self.prices[key]=deepcopy(q)
                summary["fresh"]+=1
                if q[0]["why"]=="calculation-limit":
                    summary["cold_timeout"]+=1
                return q
            outcome=deepcopy(self.prices[key])
            summary["paired"]+=1
            if outcome[0]["why"]=="calculation-limit":
                summary["retained_timeout"]+=1
            return outcome

        with patch.object(controller.MaterialWork,"quote",lookup):
            yield summary
        self.seen.update(summary)
        self.histories.clear()


def trial(early,platform,variants=None):
    from scripts import flexed_v8_window_control as module
    from scripts import flexed_v8_last_window as terminal
    grids={}
    def measure(n,bits,phase,h,body,site="S1",variant="current",**kwargs):
        # A fresh table for each exogenous tape. No cross-robot reuse.
        key=(n,phase,kwargs.get("tape"))
        if key not in grids:
            grids.clear()
            grids[key]=ClockBook(n,phase)
        table=grids[key]
        with table.apply(site,variant) as trace:
            v=mission(n,bits,phase,h,body,site,variant,**kwargs)
        return dict(v,paired_clock=True,cpu_calls=dict(trace))
    if early:
        mission=module.mission
        with patch.object(module,"mission",measure):
            yield from module.run(platform,measured=True)
    else:
        mission=terminal.mission
        settings=terminal.PACE if variants is None else variants
        with patch.object(terminal,"mission",measure):
            yield from terminal.trials(platform,settings,measured=True)


def verify(rows,early):
    from scripts.flexed_v8_window_control import checks,POLICIES
    from scripts.flexed_v8_last_window import check,PACE
    if any(not r.get("paired_clock") or r["formula"] or r["sparse"] for r in rows):
        raise ValueError("Unpaired or incomplete measurement")
    book=checks(rows,paired_cpu=True) if early else check(rows,(*POLICIES,*PACE))
    for u in rows:
        if u["method"] not in POLICIES:
            continue
        k=u["group"],u["clock"],u["mask"]
        if early:
            k+=(u["site"],)
        base=book[k+("current",)]
        p=base["primary"]
        prefix=lambda v:[x for x in v["decisions"] if x[0]<p]
        if (prefix(u)!=prefix(base) or u["primary"]!=p or u["primary_at"]!=base["primary_at"]
                or u["clock"]=="no-window" and (u["G"] or u["P"])):
            raise ValueError("An intervention reached a different public prefix")
    return book


if __name__=="__main__":
    from argparse import ArgumentParser
    from scripts.flexed_v8_window_clocks import platform
    p=ArgumentParser()
    p.add_argument("position",choices=("early","last"))
    p.add_argument("data",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    early=args.position=="early"
    if not args.read:
        with args.data.open("x",encoding="utf-8") as f:
            for r in trial(early,platform()):
                print(json.dumps(r,allow_nan=False),file=f)
    data=[json.loads(l) for l in args.data.read_text().splitlines()]
    audit=verify(data,early)
    kept=[r for r in data if r["method"]!="current" or r["site"]=="S1" or not early]
    totals=Counter()
    for v in kept:
        totals.update(v["cpu_calls"])
    print("positions by strategy",len(audit),"simulator runs",len(kept),
          "calculation stops charged",sum(r["expired"] for r in kept),dict(totals))
