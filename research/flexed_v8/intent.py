"""Incremental work updates on a stationary, publicly enumerated inspection scope.

A later partial list can narrow the open checks, never the original scope.
The only things that remove an obligation are actual accepted observations.
"""
from dataclasses import dataclass
from typing import Tuple


def reconcile(previous,sites,work,known,*,initial,rule="cracked"):
    """Reconcile full and residual work proposals. Never synthesize a first plan."""
    if work is None:
        return previous
    if not isinstance(work,dict) or work.get("finish")!="H" or work.get("detail_if")!=rule:
        return ()
    entries=work.get("sweep")
    if (not isinstance(entries,list) or any(type(k) is not str for k in entries)
            or len(entries)!=len(set(entries))):
        return ()
    survey=tuple(k for k in entries if k in sites)
    legal={"D"+k[1:] for k in sites if known.get(k) is True}
    if set(entries)-set(survey)-legal:
        return ()
    if len(survey)==len(sites):
        return survey
    if initial or not previous or set(previous)!=set(sites):
        return ()
    settled={k for k in sites if type(known.get(k)) is bool}
    missing=set(sites)-settled
    if not missing.issubset(survey):
        return ()
    # Keep evidence prerequisites of resolved shell checks, including any
    # triggered ID still owed. State.work re-derives that obligation.
    return tuple(k for k in previous if k in settled)+tuple(k for k in survey if k in missing)


@dataclass(frozen=True)
class Intention:
    order: Tuple[str,...] = ()
    on_record: bool = False
    on_finish: bool = False
    on_owed: bool = False
    on_order: bool = False
    on_pair: bool = False
    on_pair_leg: bool = False
    on_survey: bool = False
    after_survey: Tuple[str,...] = ()

    def update(self,sites,reply,known,conflict,*,rule="cracked"):
        if conflict or not isinstance(reply,dict):
            return Intention()
        work=reply.get("work")
        if work is None and "work" in reply:
            return Intention()
        order=reconcile(self.order,sites,work,known,initial=not self.order,rule=rule)
        if not order:
            return Intention()
        if work is None:
            return self
        # No implied consent from a list, health classification or terminal
        # state alone. The model may explicitly revoke either prior commitment.
        local=work.get("on_record")
        final=work.get("on_finish")
        follow=self.after_survey if order==self.order else ()
        if "after_survey" in work:
            raw=work["after_survey"]
            follow=(tuple(raw) if isinstance(raw,list) and len(raw)==len(sites)
                    and all(type(k) is str for k in raw) and set(raw)==set(sites) else ())
        return Intention(order,
             self.on_record if "on_record" not in work else local=="local_detail",
             self.on_finish if "on_finish" not in work else final=="return_verified",
             self.on_owed if "on_owed" not in work else work["on_owed"]=="on_return",
             (self.on_order if "on_order" not in work else work["on_order"]=="any_released")
             and not any(k.startswith("D") for k in work.get("sweep",())),
             self.on_pair if "on_pair" not in work else work["on_pair"]=="released_pair",
             (self.on_pair_leg if "on_pair_leg" not in work else work["on_pair_leg"]=="released_leg")
             and work.get("on_order","any_released")=="any_released"
             and work.get("on_owed","on_return")=="on_return"
             and work.get("on_pair","released_pair")=="released_pair",
             self.on_survey if "on_survey" not in work and order==self.order else work.get("on_survey")=="group",
             follow)


def local_grant(opt,intent):
    """Whether the existing controller can honor this local continuation."""
    return bool(opt.get("standing_offer") and opt.get("unique_closeup")
                and getattr(intent,"on_record",False) is True)


def local_action(intent,prior,at,reply,ledger,source):
    """A prior consent, no conflicting action, a grounded new positive, and no movement."""
    if (not prior.on_record or not intent.on_record or at not in prior.order or at not in intent.order
            or ledger.conflict or ledger.violations or ledger.facts.get(at) is not True
            or ledger.rows[at]["evidence_image_id"]!=source or reply.get("report")
            or (reply.get("action") or {}).get("type")!="record"):
        return None
    k="D"+at[1:]
    if k not in ledger.facts and ledger.permits(k):
        return k
    return None


def release_finish(prior,now,reply,ledger,goal):
    """Do not turn an incomplete/refused status, observed conflict or new goal into a report."""
    action=reply.get("action") or {}
    return bool(prior.on_finish and now.on_finish and now.order and not ledger.violations
        and not ledger.conflict and ledger.permits("H") and not reply.get("report")
        and ((action.get("type")=="move" and goal=="H") or action.get("type")=="record"))
