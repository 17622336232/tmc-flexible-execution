"""Complete simulated interventions using measured exposures and write clocks.

No model client. The hidden sign vector and the job's service tape are
properties of the camera double only. The robot gets the same pre-task
history in every arm. The grade is calculated after the run.
"""
from contextlib import ExitStack
from dataclasses import replace
from itertools import product
from time import perf_counter
from unittest.mock import patch

from research.flexed_v8.conditional_choice import reserve
from research.flexed_v8.scalar_read import shape
from scripts import flexed_v8_field_protocol as field
from scripts.flexed_v8_split_calibration import install
from scripts.flexed_v8_preference_control import observed
from scripts.flexed_v8_width_control import (
    entry,study,controls,replay,BANK,read,prior,Calendar,Camera,PHASES)
from scripts.flexed_v8_window_clocks import platform


MODES=("policy","each","without-cut","all-four","three-one")
MATCH={"blocked":82,"cracked":85}


def policy(sensor,variant):
    if variant not in MODES:
        raise ValueError("Unknown control")
    return dict(scalar_camera=True,scalar_shapes=[shape(sensor,sensor.first)],
               split_survey=variant in ("policy","three-one"),
               disable_grouping=variant=="each")


def select_tape(sample):
    class Recorded(Camera):
        """Clock lookup after dispatch by the *issued* job only."""
        def slot(self):
            before=self.periods
            sites=getattr(self.dispatch_signal,"sites",())
            if sites and sites[0].startswith("S"):
                if len(sites)==1:
                    job=sample["each"]
                    i=int(sites[0][1:])-1
                elif tuple(sites)==("S1","S2","S3","S4"):
                    job,i=sample["joint"],0
                elif tuple(sites)==("S1","S2","S3"):
                    job,i=sample["split"],0
                else:
                    raise ValueError("No matched service clock")
                t=job["duration"][i]
                up=job["write_s"][i]
                self.periods=(t,up,t,up)
            try:
                return super().slot()
            finally:
                self.periods=before

        def request(self,prompt,data,images):
            qs=data.get("question_photos",[])
            # A previously retained D exposure can be legitimately read
            # while the vehicle holds at another station. The common
            # synchronous detail clock still charges a full service.
            retained=(len(qs)==1 and qs[0]["view"].startswith("D") and
                      qs[0]["view"] not in self.accepted and not data.get("current_image_id"))
            if (not qs or not self.dispatch_signal and not retained or
                    self.dispatch_signal and tuple(q["view"] for q in qs)!=self.dispatch_signal.sites):
                raise ValueError("Unpriced question, clarification or replan")
            if ("instrument" in data)!=qs[0]["view"].startswith("S"):
                raise ValueError("Wrong camera role")
            return super().request(prompt,data,images)
    return Recorded


def fixed(mode,plan,frame,schema,costs,options,scope):
    # Forced controls test feasibility of a schedule, never autonomy.
    started=perf_counter()
    if (not scope.combine or not scope.defer or not scope.parallel or plan.batch or plan.named
            or not plan.width_implicit or not plan.delay or not plan.advance):
        raise ValueError("A control changed the original grant")
    split=mode=="three-one"
    edited=replace(plan,batch=not split,split_at=3 if split else 0)
    paths={edited.route({},w,split) for w in edited.active_bits({})}
    proof=reserve(paths,frame,costs.goals,options,until=started+options["compute_ms"]*.001)
    if not proof["ok"]:
        raise ValueError("A controlled intervention could not be jointly verified")
    return dict(changed=True,preferred="each",selected="split" if split else "together",
            why="control-only",proof=proof,split_at=edited.split_at,set_deferred=split,
            compute_s=perf_counter()-started)


def mission(n,bits,phase,mode,offer,prior_data,bank,clock,physics,trace=None):
    sensor=controls(study(n))["inspection"]
    if (clock["instrument"]!=shape(sensor,sensor.first) or clock["field"]!=sensor.first
            or clock["cut"]!=3 or tuple(clock["order"])!=("S1","S2","S3","S4")):
        raise ValueError("Changed release context or clock")
    options=policy(sensor,mode)
    grid=Calendar(physics,study(n)["transfer"]["scene"])
    outcome={}
    base=field.calibrate
    def history(cfg,h,reg):
        return install(base(cfg,h,reg),bank,sensor)
    def check(events,cam):
        obs=observed(events,cam)
        first=[v for v in events if v.get("stage")=="grouping"]
        if len(first)!=int(mode!="each"):
            raise ValueError("Missing decision")
        q=first[0] if first else {}
        issued=tuple(cam.widths)
        name={1:"each",3:"three-one",4:"all-four"}[issued[0]]
        size={"each":4,"all-four":1,"three-one":2}[name]
        if ((mode in ("each","all-four","three-one") and mode!=name) or
                q and q["selected"]!={"each":"each","all-four":"together","three-one":"split"}[name]
                or issued[:size]!={"each":(1,1,1,1),"all-four":(4,),"three-one":(3,1)}[name]):
            raise ValueError("Commitment did not match the issued first stage")
        for j in range(2,2+size):
            if j not in cam.sent:
                raise ValueError("Missing scalar submission")
        if not all(x in cam.final_exposures for x in ("S1","S2","S3","S4")):
            raise ValueError("No four primary receipts")
        if name=="three-one":
            first_leg=[v for v in events if v["event"]=="advance" and v["step"]==2]
            if any(v["site"]!="S4" or not v["local_write"]<=v["t"]<cam.ends[2] for v in first_leg):
                raise ValueError("Premature or stale collection")
        outcome.update(width=name,changed=bool(q.get("changed")),why=q.get("why","held"),
                       split_check=q.get("segment_check"),proof=bool(q.get("proof",{}).get("ok")),
                       first_clock=round(cam.ends[2]-cam.starts[2],6),delivered=obs["adopted"],
                       adopted_P=obs["timely"],cross_read=obs["secondary_grouped"])
        if trace:
            trace(events,cam)
    with ExitStack() as stack:
        stack.enter_context(patch.object(field,"calibrate",history))
        if mode=="all-four":
            stack.enter_context(patch("research.flexed_v8.paired_choice.first_batch",
                lambda *args,**kw:fixed(mode,*args)))
        if mode=="three-one":
            def fixed_split(w,frame,old,t):
                result=fixed(mode,w.plan,frame,w.book.schema,w.robot.costs,w.loop.options,w.robot.timing_scope)
                return dict(result,compute_s=perf_counter()-t)
            stack.enter_context(patch("research.flexed_v8.split_survey.compare",fixed_split))
        data=replay(n,bits,phase,"frozen-flexed",offer,prior_data,grid,watch=check,
                    clock_class=select_tape(clock),experiment=options)
    return dict(n=n,mask="".join(str(int(v)) for v in bits),tape=clock["block"],phase=phase,
                mode=mode,thin=grid.stats["sparse"],missing=grid.stats["fallbacks"],**outcome,**data)


def trials(field_name,bank):
    n=MATCH[field_name]
    cfg=study(n)
    sensor=controls(cfg)["inspection"]
    h=prior(n-7,read(BANK))
    offer=entry(n,"flexed",protocol=study)
    if set(offer["work"])&{"on_read","on_follow"} or not cfg["local_photography"]:
        raise ValueError("Different authority in the earlier program")
    clocks=[s for s in bank["split_history"] if s["instrument"]==shape(sensor,sensor.first)]
    if len(clocks)!=4 or len({v["block"] for v in clocks})!=4:
        raise ValueError("Expected four timing blocks")
    physics=platform()
    for i,(tape,bits,phase) in enumerate(product(clocks,product((False,True),repeat=4),PHASES)):
        k=i%len(MODES)
        for mode in MODES[k:]+MODES[:k]:
            yield mission(n,bits,phase,mode,offer,h,bank,tape,physics)
        if i%80==79:
            print(field_name,"finished block",(i+1)//80,flush=True)
