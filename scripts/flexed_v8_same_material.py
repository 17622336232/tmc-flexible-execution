"""Private, explicitly counterfactual playback of a normal offer and camera reads.

Donor controls must have bound singleton returns in this same task. Use
only the pre-existing photo bytes and the observation that was attached to
those bytes. Never supply a value on a missing image. Travel uses either
an explicit clock model or medians of recorded legs on the same layout. The grader and service are never present in execution.
"""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8.mobile_baselines import read_instruction
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_material_ablation import run
from scripts.flexed_v8_material_control import MODES
from scripts.flexed_v8_material_protocol import (CLOCK,WRITES,WRITE_HASH,RELATION_GROUPS,STRUCTURED_GROUPS,
                                                EXECUTED_SHARED as SHARED_GROUPS,RECEIPT_GROUPS,FORECAST_GROUPS,RELEASE_GROUPS,
                                                TRANSFER_GROUPS,history_path,controls,trial,files,ARM,BASE)

RECENT=RELEASE_GROUPS+TRANSFER_GROUPS


class Unsupported(Exception):
    """Unavailable material or incompatible request. Never synthesize a score."""


def authorized_call(cfg,method,q):
    if q["model"]!=cfg["model"] or q["reasoning_effort"]!=cfg["effort"]:
        return False
    data=q["input"]
    if "authorized_task" in data:
        return data["authorized_task"]==cfg["instruction"] and data.get("task",cfg["instruction"])==cfg["instruction"]
    # SRDrone uses a text-only critique and experience pass. They can
    # certify a flight's clock, never supply observations for another arm.
    fields={"task","scene","plan_xml","evaluation"}
    return (method=="srdrone" and not q["image_sha256"] and data.get("task")==cfg["instruction"]
            and set(data) in (fields,fields|{"analysis","constraints"}))


def verified_run(cfg,method):
    path=BASE/cfg["id"]
    ep=path/method
    if not (ep/"digests.json").is_file():
        raise Unsupported("unsealed")
    reg=path/"registration.json"
    if read(reg)["config"]!=cfg or read(ep/"start.json")["registration"]!=digest(reg):
        raise ValueError("Unexpected version")
    files(cfg,read(reg))
    for key,expected in read(ep/"digests.json").items():
        if digest(ep/key)!=expected:
            raise ValueError("Changed log or image")
    p=ep/"private/robot"
    calls=lines(p/"model_calls.jsonl")
    checks=calls
    if cfg.get("receipt_guard"):
        from scripts.flexed_v8_confirm_audit import context
        checks,_=context(cfg,p,calls,lines(p/"scheduler.jsonl"))
    for q in checks:
        if not authorized_call(cfg,method,q):
            raise ValueError("Incompatible deployment")
    return p,calls


def seconds(job):
    return job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"]


def pixels(root,job,view):
    ids=shown_ids(job["input"])
    if len(ids)!=1 or len(job["image_sha256"])!=1:
        raise Unsupported("not-single-image")
    meta=read(root/(ids[0]+".json"))
    data=(root/(ids[0]+".jpg")).read_bytes()
    if (not meta["key"]==view or meta["image_id"]!=ids[0] or
            meta["sha256"]!=job["image_sha256"][0] or sha256(data).hexdigest()!=meta["sha256"]
            or meta["received"]>job["dispatched_monotonic_seconds"]):
        raise ValueError("Image binding")
    return data


class Measured:
    """Clock for a single layout, isolated from the decision estimates.

    Include every *completed* observed movement between this pair of
    stations on this layout. A compound home or via leg is indivisible.
    A photograph can fill the private buffer only with its actual bytes.
    Poses at different stations cannot be interchanged. The video-only
    pool can never answer a question or create a release.
    """
    def __init__(self,cfg,*,omit_motion=()):
        from collections import defaultdict
        from statistics import median
        from scripts.flexed_v8_mobile_analysis import clock_data
        if not set(omit_motion)<=set(ARM)-{"flexed"}:
            raise ValueError("Exclude only other flight clocks")
        observed=defaultdict(list)
        self.motion_sources=defaultdict(list)
        self.visits=[]
        self.frames={}
        self.missing=None
        for arm in ARM:
            root,_=verified_run(cfg,arm)
            flight=root.parent/"flight"
            if any(e["event"]=="move_failure" for e in lines(flight/"flight.jsonl")):
                continue
            spans=clock_data(root.parent.parent)[1]
            prior="H"
            duration=0.
            for a,b,kind,k in spans:
                if kind=="move":
                    duration+=b-a
                    if k.startswith(("via-","home-leg-")):
                        continue
                    if arm not in omit_motion:
                        observed["move",prior,k].append(duration)
                        self.motion_sources[prior,k].append(arm)
                    prior=k
                    duration=0.
                elif prior==k and not duration:
                    observed["photo",k,k].append(b-a)
                else:
                    raise ValueError("Unbound stop")
            # The physical timer starts immediately before the start log.
            # Bind by the actual close event, not floating clock equality.
            closed={v["name"]:v for v in lines(flight/"flight.jsonl") if v["event"]=="camera_end"}
            shots={(k,b):a for a,b,kind,k in spans if kind=="photo"}
            if len(shots)!=len(closed):
                raise ValueError("Missing camera clock")
            for name,end in closed.items():
                p=flight/(name+".json")
                meta=read(p)
                k=meta["key"]
                jpeg=p.with_suffix(".jpg")
                if (meta["image_id"]!=name or end["key"]!=k or not meta["ros_stamp"]>meta["after"]
                        or not meta["camera_begin"]<=shots[k,end["t"]]<=meta["received"]<=end["t"]
                        or digest(jpeg)!=meta["sha256"] or end["sha256"]!=meta["sha256"]):
                    raise ValueError("Changed photograph")
                self.frames.setdefault(k,jpeg)
        self.costs={k:median(v) for k,v in observed.items()}

    def __call__(self,kind,src,dst):
        if kind=="move":
            self.visits.append((src,dst))
        if (kind,src,dst) not in self.costs:
            self.missing="unobserved-leg"
            raise Unsupported(self.missing)
        return self.costs[kind,src,dst]


class Recording:
    def __init__(self,n,donor,clock=None):
        self.clock=clock
        self.measured=clock is not None
        self.cfg=cfg=trial(n)
        self.schema=controls(cfg)["inspection"]
        source,ordinary=verified_run(cfg,"flexed")
        if not ordinary or not (ordinary[0].get("output") or {}).get("work"):
            raise Unsupported("no-opening-offer")
        self.start=ordinary[0]
        self.first=pixels(source,self.start,"H")
        departure=lines(source.parent/"flight/flight.jsonl")[0]
        if (departure["event"]!="start" or not departure.get("goals",{}).get("H")
                or {k:v for k,v in departure["goals"].items() if k!="H"}!=read(
                    BASE/cfg["id"]/"registration.json")["goals"]):
            raise ValueError("Mismatched starting geometry")
        self.goals=departure["goals"]
        root,calls=verified_run(cfg,donor)
        receipts={r["call"]:r for r in lines(root/"scheduler.jsonl") if r["event"]=="receipt"}
        self.material={}
        self.sensors={}
        self.submit={}
        self.observed={}
        self.question_context={}
        self.messages={}
        self.setup={}
        self.overhead=sum(self.start.get("preparation_seconds",{}).values())
        for i,job in enumerate(calls,1):
            q=job["input"].get("question_photos")
            if not q:
                continue
            if len(q)!=1:
                raise Unsupported("different-question-width")
            if job.get("error"):
                raise Unsupported("service-failure")
            key=q[0]["view"]
            if key in self.material:
                raise Unsupported("repeated-question")
            records=(job.get("output") or {}).get("records") or []
            if (len(records)!=1 or key not in receipts.get(i,{}).get("accepted",[])
                    or job["instructions_sha256"]!=sha256(read_instruction(self.schema).encode()).hexdigest()
                    or records[0].get("evidence_image_id")!=q[0]["image_id"]
                    or q[0]["field"]!=self.schema.name(key) or records[0].get("object_id")!=key):
                raise Unsupported("incompatible-or-unresolved")
            self.material[key]=pixels(root,job,key)
            self.sensors[key]=(seconds(job),records[0])
            self.setup[key]=sum(job.get("preparation_seconds",{}).values())
            self.overhead+=self.setup[key]
            self.messages[key]=job["output"]
            payload=job["input"]
            self.question_context[key]=(job["instructions_sha256"],
              payload.get("current_image_id")==q[0]["image_id"],payload.get("geometry",{}).get("station"))
            at=job.get("connection_phase_seconds",{}).get("submitted")
            if self.measured and (at is None or not 0<=at<=seconds(job)):
                raise Unsupported("unobserved-write")
            self.submit[key]=at
            self.observed[key]={v["object_id"]:v["facts"] for v in job["input"].get("records",())}
        if not self.material:
            raise Unsupported("no-dedicated-sensors")

    def __call__(self,body):
        return Playback(body,self)


class Playback:
    def __init__(self,body,tape):
        from types import SimpleNamespace
        self.env=body
        self._tape=tape
        self.env.pixels=self.pixels
        if tape.measured:
            self.env.goals=deepcopy(tape.goals)
            self.env.action_clock=tape.clock
        self.submissions={}
        self.calls=0
        self.request_budget=SimpleNamespace(limit=14)
        self.wall_seconds=0.
        self.dispatch_signal=None
        self.asked=[]
        self.held=None
        self.used=set()

    def pixels(self,k):
        if k=="H":
            return self._tape.first
        if k not in self._tape.material:
            if self._tape.measured and k in self._tape.clock.frames:
                # Local-only. slot() and request() still refuse any
                # unmatched service, including a locally retained view.
                return self._tape.clock.frames[k].read_bytes()
            raise Unsupported("absent-photo")
        return self._tape.material[k]

    def write_elapsed(self):
        self.submissions[self.calls]=self._tape.submit[self.held]
        return self.submissions[self.calls]

    def slot(self,k=None):
        k=k or self.env.active
        start=self.env.now
        self.held=k
        if k=="H":
            dt=seconds(self._tape.start)
        elif k in self._tape.sensors and k not in self.used:
            dt=self._tape.sensors[k][0]
        else:
            raise Unsupported("unobserved-service")
        self.wall_seconds+=dt
        self.env.spans.append((start,start+dt,"model",self.calls))
        return start+dt

    def request(self,prompt,data,images):
        q=data.get("question_photos") or []
        if not self.calls:
            if (data["authorized_task"]!=self._tape.cfg["instruction"] or q or
                    len(images)!=1 or images[0]["data"]!=self._tape.first):
                raise ValueError("Different opening input")
            self.calls=1
            self.env.now=self.slot("H")
            return deepcopy(self._tape.start["output"])
        if not q:
            raise Unsupported("ordinary-handoff")
        if len(q)!=1:
            raise Unsupported("new-width")
        key=q[0]["view"]
        if self.dispatch_signal is None:
            self.calls+=1
            self.env.now=self.slot(key)
        pic=q[0]["image_id"]
        if key in self.used or self.held!=key or key not in self._tape.sensors:
            raise Unsupported("changed-inference")
        at=next(a for a,_,job,call in self.env.spans if job=="model" and call==self.calls)
        if (len(images)!=1 or images[0]["data"]!=self.pixels(key) or shown_ids(data)!=[pic]
                or read(self.env.root/(pic+".json"))["received"]>at
                or q[0]["field"]!=self._tape.schema.name(key)):
            raise ValueError("Unbound historical inference")
        if self._tape.measured:
            known={v["object_id"]:v["facts"] for v in data.get("records",())}
            if known!=self._tape.observed[key]:
                raise Unsupported("different-observed-fields")
            actual=(sha256(prompt.encode()).hexdigest(),data.get("current_image_id")==pic,
                    data.get("geometry",{}).get("station"))
            if actual!=self._tape.question_context[key]:
                raise Unsupported("different-camera-context")
        self.used.add(key)
        self.asked.append((key,pic))
        # Rename only the exposure handle of the virtual flight. Preserve
        # the original pixels, requested field, object and reported facts.
        row=deepcopy(self._tape.sensors[key][1])
        row["evidence_image_id"]=pic
        if self._tape.measured:
            return dict(deepcopy(self._tape.messages[key]),records=[row])
        return dict(records=[row])

    def required(self,delivered,submitted):
        if self._tape.measured and [k for k,_ in self.asked]!=list(self._tape.sensors):
            raise Unsupported("changed-service-order")
        if set(delivered)!=set(self._tape.sensors):
            raise Unsupported("different-final-fields")
        if any(r["facts"]!=self._tape.sensors[r["object_id"]][1]["facts"] for r in submitted):
            raise ValueError("Changed measurement")
        return set(delivered)


def combine_prefix(n,donor):
    """Try the exact prefix that handed back before a camera reminder.

    Continue with surveyed donor calls only if attachment, field, issued
    query, accepted prefix facts and observed order are compatible. A
    missing donor is a support gap, never a zero or a fast success.
    """
    cfg=trial(n)
    clock=Measured(cfg)
    own=Recording(n,"flexed",clock)
    tape=Recording(n,donor,clock)
    lead=list(own.sensors)
    if (not lead or lead!=list(tape.sensors)[:len(lead)] or
            not any(set(v)&{"incomplete","pending","missing","unresolved","未完成"}
                    for v in own.messages.values())):
        raise Unsupported("no-compatible-status-prefix")
    for key in lead:
        if (own.observed[key]!=tape.observed[key] or
                own.sensors[key][1]["facts"]!=tape.sensors[key][1]["facts"]):
            raise Unsupported("different-observed-fields")
        tape.overhead+=own.setup[key]-tape.setup[key]
        for name in ("material","sensors","submit","messages","setup","question_context"):
            getattr(tape,name)[key]=getattr(own,name)[key]
    return tape


def join_receipts(n,donor):
    tape=combine_prefix(n,donor)
    clock,cfg=tape.clock,tape.cfg
    observations=[]
    source=history_path(cfg) if n in SHARED_GROUPS+RECEIPT_GROUPS+FORECAST_GROUPS+RECENT else WRITES
    history=dict(read(cfg["history"]),two_views=read(source))
    for kind,flags in (("without-list-scope",dict(separate_outstanding=False)),
                       ("scoped",dict(separate_outstanding=True))):
        clock.missing=None
        try:
            result=run(n,(),0.,"full",history,recording=tape,extras=flags)
            observations.append(dict(result,interface=kind,status="conditional"))
        except Unsupported as e:
            observations.append(dict(interface=kind,status=clock.missing or str(e)))
    return observations


def paired_execution(n,history,tape,mode,*,examine=None):
    """One-factor intervention at the time the live policy would depart.

    "hold-P" declines only actual P decisions. "no-P" removes P before
    ranking and can pick a different move. Never conflate the two.
    """
    from unittest.mock import patch
    from research.flexed_v8 import material_execution as executor
    incumbent=executor.select
    veto=[]
    active=[]
    def replay(env):
        actor=tape(env)
        active.append(actor)
        return actor
    replay.measured=tape.measured
    def choose(*args,**kwargs):
        choice=incumbent(*args,**kwargs)
        name,_,key=mode.partition("@")
        position=active[0].calls if active else 0
        matched=(not key or choice.get("target")==key or key=="step"+str(position))
        if name in ("hold-P","hold-G") and choice["selected"][0]==name[-1] and matched:
            veto.append(choice["selected"])
            # The real code takes no action, and keeps the existing
            # deferral status. All subsequent inputs are still checked.
            return dict(choice,selected="W",delayed=args[2],why="control-hold")
        return choice
    with patch.object(executor,"select",choose):
        settings={"protect_next_wait":mode!="no-protection","observed_rate":mode=="local-rate"}
        if mode=="old-order":
            settings.update(return_sweep=False,serve_known=False,reopen_local=False,
                            exchange_at_receipt=False,schedule_historical=False)
        elif mode=="no-return-order":
            settings.update(return_sweep=False,serve_known=False)
        elif mode=="no-known":
            settings.update(serve_known=False)
        elif mode=="no-reopen":
            settings.update(reopen_local=False)
        elif mode=="no-on-arrival":
            settings.update(exchange_at_receipt=False)
        elif mode=="no-window":
            settings.update(forecast_released=False)
        elif mode=="no-release":
            settings.update(schedule_released=False)
        elif mode=="unweighted":
            settings.update(balance_layouts=False)
        elif mode=="no-remote":
            settings.update(schedule_historical=False)
        result=run(n,(),0.,mode if mode in MODES else "full",history,recording=replay,extras=settings,examine=examine)
    return dict(result,holds=len(veto))


def audit(n,*,measured=False,by_site=False,by_step=False):
    if (by_site and by_step) or ((by_site or by_step) and not measured):
        raise ValueError("Choose a single intervention with measured clocks")
    cfg=trial(n)
    files(cfg)
    if n in STRUCTURED_GROUPS+SHARED_GROUPS+RECEIPT_GROUPS+FORECAST_GROUPS+RECENT and not measured:
        raise ValueError("Write-gated controller requires a written clock")
    clock=Measured(cfg) if measured else None
    if measured and digest(WRITES)!=WRITE_HASH:
        raise ValueError("Changed degree of support")
    source=history_path(cfg) if n in SHARED_GROUPS+RECEIPT_GROUPS+FORECAST_GROUPS+RECENT else WRITES if measured else CLOCK
    history=dict(read(cfg["history"]),two_views=read(source))
    rows=[]
    for donor in ARM:
        try:
            tape=Recording(n,donor,clock)
        except Unsupported as error:
            rows.append(dict(group=n,source=donor,status=str(error)))
            continue
        variants=((*MODES,"hold-P","hold-G","no-protection","local-rate") if measured else
                  (*MODES,"protected","local-rate"))
        if n in FORECAST_GROUPS+RECENT:
            variants+=("unweighted",)
        if n in RECENT:
            variants+=("no-release",)
        if n in TRANSFER_GROUPS:
            variants+=("no-window",)
        if n in RECEIPT_GROUPS+FORECAST_GROUPS+RECENT:
            variants+=("old-order","no-return-order","no-known","no-reopen","no-on-arrival","no-remote")
        if by_site:
            variants=("full",)+tuple("hold-"+leg+"@"+view+str(i)
                         for leg in ("P","G") for view in ("S","D") for i in range(1,cfg["count"]+1))
        if by_step:
            variants=("full",)+tuple("hold-"+p+"@step"+str(i)
                         for i in range(2,len(tape.sensors)+2) for p in ("P","G"))
        for mode in variants:
            extra=mode in ("protected","local-rate")
            if measured:
                clock.missing=None
            try:
                if measured:
                    result=paired_execution(n,history,tape,mode)
                else:
                    result=run(n,(),0.,"full" if extra else mode,history,recording=tape,extras=dict(
                               protect_next_wait=extra,observed_rate=mode=="local-rate"))
                if measured:
                    if clock.missing:
                        raise Unsupported(clock.missing)
                    result.update(preparation=round(tape.overhead,6),clock="measured",
                                  before_processing=round(tape.overhead+result["elapsed"],6))
                rows.append(dict(result,group=n,source=donor,mode=mode,status="conditional"))
            except Unsupported as error:
                reason=(clock.missing if measured and clock.missing else str(error))
                rows.append(dict(group=n,source=donor,mode=mode,status=reason))
    return rows


def controlled_table(indices):
    """Evaluate only the deployed arm's own recorded offer and later photos.

    A slot with a failed, missing, incompatible or unsafe observation is
    reported as a gap. No different controller supplies a visual answer.
    Unlike the online table, a smaller delta favors the ablated option.
    """
    for n in indices:
        cfg=trial(n)
        root=BASE/cfg["id"]/"flexed"
        passed=read(root/"grade.json")["strict"]
        modes=("full","hold-P","hold-G","no-P","no-G","no-delay","no-second","wait","fixed")
        if n in FORECAST_GROUPS+RECENT:
            modes+=("unweighted",)
        if n in RECENT:
            modes+=("no-release",)
        if n in TRANSFER_GROUPS:
            modes+=("no-window",)
        history=dict(read(cfg["history"]),two_views=read(history_path(cfg)))
        failure=None
        try:
            tape=Recording(n,"flexed",Measured(cfg))
        except Unsupported as exc:
            failure=str(exc)
        base=None
        for mode in modes:
            row=dict(group=n,mode=mode,online_pass=passed,status="",elapsed=None,
                     delta=None,wait=None,travel=None,calls=None,local=None,forward=None,denied=None)
            if failure:
                row.update(status=failure)
                yield row
                continue
            tape.clock.missing=None
            try:
                if not passed:
                    raise Unsupported("no-strict-delivery")
                if mode!="full" and base is None:
                    raise Unsupported("no-reference")
                result=paired_execution(n,history,tape,mode)
                if tape.clock.missing or result["expired"]:
                    raise Unsupported(tape.clock.missing or "timed-out-control")
                if mode=="full":
                    base=result
                if result["calls"]!=base["calls"]:
                    raise ValueError("Unmatched service count")
                row.update(status="conditional",elapsed=result["elapsed"],
                           delta=round(result["elapsed"]-base["elapsed"],6),wait=result["wait"],
                           travel=result["travel"],calls=result["calls"],
                           local=result["P"],forward=result["G"],denied=result["holds"])
            except Unsupported as e:
                row.update(status=tape.clock.missing or str(e))
            yield row


def evidence_table(path,data):
    from csv import DictWriter
    with path.open("x",newline="") as f:
        w=DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


if __name__=="__main__":
    ap=ArgumentParser()
    scopes=(RELATION_GROUPS+STRUCTURED_GROUPS+SHARED_GROUPS+RECEIPT_GROUPS+
            FORECAST_GROUPS+RECENT)
    ap.add_argument("group",type=int,choices=scopes)
    ap.add_argument("--measured",action="store_true")
    ap.add_argument("--by-site",action="store_true")
    ap.add_argument("--by-step",action="store_true")
    ap.add_argument("file",type=Path)
    args=ap.parse_args()
    results=audit(args.group,measured=args.measured,by_site=args.by_site,by_step=args.by_step)
    write(args.file,results)
    for item in results:
        print(item["source"],item.get("mode",""),item["status"],item.get("elapsed"),item.get("calls"))
