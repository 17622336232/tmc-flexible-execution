"""Evaluate visible choices on actual ordinary offers and controlled services.

Keep three sources separate: the signed task, causal history fixed before
the layout, and the simulated actuator. Only the latter knows future
durations and measurements. It returns no data to price a pending service.
"""
from copy import deepcopy
from unittest.mock import patch

from research.flexed_v8 import conditional_choice as choice
from research.flexed_v8.phase_history import calibrated
from scripts.flexed_v8_receipt_harness import execute
from scripts.flexed_v8_choice_history import snapshots,STAGES,GROUPS
from scripts.flexed_v8_choice_gate import DEPLOY
from scripts.flexed_v8_handoff_clocks import augmented
from scripts.flexed_v8_preference_control import observed
from scripts.flexed_v8_reverse_control import forced
from scripts.flexed_v8_width_control import (Camera,Calendar,DUOS,controls,prior,study,mission_costs,
    entry,calibrate,read,BANK,PHASES)

OPTIONAL=(82,83,85,86)


def sources(n,bank,clocks):
    cfg=study(n)
    sensor=controls(cfg)["inspection"]
    prior_bank=prior(n-7,read(BANK))
    old=calibrate(cfg,mission_costs(cfg,prior_bank),None)
    # Replace only the typed panels. Do not convert a new sensor to
    # the old one or move any episode's answers into an earlier stage.
    h=calibrated(old,bank,sensor,controls(cfg)["policy"]["min_rows"],panel_only=True)
    return cfg,h,entry(n,"flexed",protocol=study),clocks


def override(target):
    """Controlled choice only. No alternate permits or timing gate."""
    def quote(p,f,l,w,s,c,o,age,allowed,*,stored=(),until=None,remote=None):
        group=p.next(f,l)
        if (not p.batch or group!=p.order or f or stored or w.at!=p.order[-1] or remote is not None):
            return choice.select(p,f,l,w,s,c,o,age,allowed,stored=stored,until=until,remote=remote)
        paths=[p.route(f,b,l) for b in p.active_bits(f)]
        hold=dict(selected="W",why="controlled-window",elapsed=age,delayed=l)
        if not target:
            return hold
        available=choice.candidates(p,group,f,paths,allowed,w.at,l,stored,o)
        action,=[v for v in available if v.mode=="P" and v.visits==(target,)]
        alt=choice.local_order(p,group,action,o)
        normal=choice.reserve(set(paths),w,c.goals,o,until=until)
        proof=choice.reserve({alt.route(f,b,l) for b in alt.active_bits(f)},w,c.goals,o,action,until=until)
        if not (normal["ok"] and proof["ok"]):
            return dict(hold,why="unproven-window")
        return dict(hold,selected=action.label,proof=proof,target=target,visits=action.visits)
    return quote


def mission(cfg,h,offer,clocks,mask,phase,*,flags=None,impose=False,intervene=None,
            calendar_class=Camera,fixed_ms=None,setup_control=None,route_calendar=None,inspect=None):
    settings=controls(cfg)
    options=settings["policy"]
    options.update(verify_observation_claims=True,observation_reduction=True)
    options.update(flags or {})
    if intervene is not None and not impose:
        raise ValueError("A controlled site needs the controlled initial width")
    bits=tuple(c=="1" for c in mask)
    cal=route_calendar if route_calendar is not None else Calendar(clocks,cfg["transfer"]["scene"])
    class Issued(calendar_class):
        def request(self,prompt,data,images):
            if not self.calls and not self.dispatch_signal:
                if (data["authorized_task"]!=cfg["instruction"] or data["records"]
                        or data["geometry"]["station"]!="H" or len(images)!=1):
                    raise ValueError("Wrong initial state")
                self.calls=1
                self.env.now=self.slot()
                return deepcopy(offer)
            return super().request(prompt,data,images)
    def start(body):
        cal.install(body)
        return Issued(body,settings["inspection"],bits,PHASES[phase],duo=DUOS[phase])
    def configure(stack,robot):
        if impose:
            stack.enter_context(patch("research.flexed_v8.paired_choice.first_batch",forced))
        if intervene is not None:
            stack.enter_context(patch("research.flexed_v8.material_execution.select",override(intervene)))
        if setup_control is not None:
            setup_control(stack,robot)
    def check(body,cam,report,log):
        delivery={r["object_id"]:r["evidence_image_id"] for r in report["records"]}
        needed=cam.required(delivery,report["records"])
        if not needed<=set(delivery) or any(e["event"]=="pair-handback" for e in log):
            raise ValueError("An extra controller turn would be needed")
        record=observed(log,cam,allow_mixed=bool(options.get("mixed_observations")))
        if inspect is not None:
            inspect(body,cam,report,log,record)
        moves=[r for r in log if r["event"]=="advance" and r["step"]==2]
        primary=next((v for v in log if v.get("stage")=="grouping"),{})
        details=[r for r in log if r.get("stage")=="pending"]
        pending=next((r for r in details if r["step"]==2),{})
        if impose and cam.widths[0]!=4:
            raise ValueError("Failed to hold width fixed")
        if intervene is not None and moves and moves[0]["site"]!=intervene:
            raise ValueError("Unregistered experiment action")
        return dict(width=cam.widths[0],widths=cam.widths,release=record["ordered_questions"],
                    timely=record["timely"],used=record["adopted_pictures"],fields=len(delivery),
                    action=moves[0]["site"] if moves else "wait",
                    selected=pending.get("selected"),options=pending.get("alternatives",()),
                    tested=pending.get("scores",{}),reason=pending.get("why"),
                    first=dict(why=primary.get("why"),changed=primary.get("changed",False),
                        fallback=primary.get("wide_fallback"),
                        signs=primary.get("release_support"),matched=primary.get("common_release"),
                        old_s=primary.get("cross_count_stress_s"),new_s=primary.get("aligned_s")),
                    pending_actions=[v["site"] for v in log if v["event"]=="advance"])
    result=execute(cfg,settings,h,start,check,configure=configure,fixed_ms=fixed_ms)
    return dict(mask=mask,phase=phase,missing=cal.stats["fallbacks"],thin=cal.stats["sparse"],**result)
