"""Frozen prefixes, independent simulated receipts. No server or physical robot.

Only the returned prefix and the real held, *unasked* image are inputs.
Later answers are explicit synthetic branches and cannot enter real tables.
"""
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import islice,product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys

from experiments.task_attack.agent import run_agent
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8 import recourse,return_pair
from research.flexed_v8.history import digest,percentile
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_recourse import prefix
from scripts.flexed_v8_mobile_packet_reply import reconstruct
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tests"))
from scripts.flexed_v8_mobile_repair_loop import Answers,Row,Timeline,SITES,record
sys.path.pop(0)


def frozen(ep):
    """Hold a controller state immediately before the old visit choice."""
    cfg=read(ep.parent/"registration.json")["config"]
    opt=cfg["policy"]
    ctx=prefix(ep,opt,state_only=True)
    if ctx:
        if not ctx["authority"]:
            raise ValueError("No return authorization")
        ctx["packet"]=[]
    else:
        p=reconstruct(ep)
        if not p or not recourse.packet_eligible(p["offer"],p["intent"],p["old"],p["ledger"],
                                               p["goal"],p["packet"],p["held"],p["reply"]):
            raise ValueError("No authorized revisit at this packet")
        # Stop exactly at the current receipt. Never load the next input.
        with (ep/"private/robot/model_calls.jsonl").open() as rows:
            last=json.loads(next(islice(rows,p["step"]-1,p["step"])))
        ctx=dict(state=p["state"],goal=p["goal"],authority=True,costs=p["costs"],receipt=p["step"],
                 intent=p["intent"],old=p["offer"],ledger=p["ledger"],packet=p["packet"],reply=p["reply"],
                 opening=p["old"],at=last["input"]["geometry"]["station"],
                 held=p["held"][0],views=last["input"]["view_history"])
    conf=ctx["state"]
    if tuple(conf.order)!=SITES or len(conf.order)!=6 or any(k[0]=="D" for k in conf.facts):
        raise ValueError("Calibration scope is a six-front sweep before the first ID")
    sealed=read(ep/"digests.json")
    def checked(path):
        if sealed[str(path.relative_to(ep))]!=digest(path):
            raise ValueError("Different physical input")
        return path
    obs=ctx["held"]
    for ext in (".jpg",".json"):
        checked(ep/"private/flight"/(obs["exposure"]+ext))
    if obs["key"]!=conf.at or sha256(obs["data"]).hexdigest()!=obs["sha256"]:
        raise ValueError("Different held exposure")
    memory=[]
    for v in ctx.pop("views"):
        path=ep/"private/robot"/v["image_id"]
        meta=read(checked(path.with_suffix(".json")))
        data=checked(path.with_suffix(".jpg")).read_bytes()
        if (sha256(data).hexdigest()!=meta["sha256"] or v["capture_ros"]!=meta["ros_stamp"]
                or meta["received"]>obs["camera_begin"] or meta["epoch"]!=obs["epoch"]):
            raise ValueError("Invalid prior view")
        memory.append((meta,dict(v,data=data)))
    return dict(ctx,config=cfg,memory=memory,source=digest(ep/"digests.json"))


class Steps(Row):
    """Direct synthetic future moves in a static test row. No geometric claims."""
    def __init__(self,directory,ctx,block):
        super().__init__(directory)
        self.goals=ctx["costs"].goals
        self.epoch=ctx["ledger"].epoch
        self.platform.evidence_scene_epoch=lambda:self.epoch
        self.active=ctx["state"].at
        self.motion=ctx["config"]["motion_budget"]-ctx["state"].motion_left
        self.visited={}
        self.frame=ctx["held"]
        self.block=block
        self.denials=0
        self.platform.check_goal=self.check
        self.ticks=self.frame["ros_stamp"]
        self.frames.update({v[0]["exposure"]:v[0] for v in ctx["memory"]})
        self.frames[self.frame["exposure"]]={k:v for k,v in self.frame.items() if k!="data"}

    def snapshot(self):
        # The test row's default poses differ from the real D camera height.
        here=self.goals[self.active]
        return dict(position={k:here[k] for k in "xyz"},yaw=here["yaw"])

    def check(self,g):
        if self.block and self.active==self.frame["key"] and self.goals[self.block]==g:
            self.denials+=1
            raise ValueError("Synthetic admission refusal")

    def photograph(self):
        key=super().photograph()
        self.ticks+=1.
        self.frames[key].update(epoch=self.epoch,ros_stamp=self.ticks,after=self.ticks-.5)
        return key


class Controlled(Answers):
    def __init__(self,ctx,assignment,omit=(),repeat=False):
        # No later image or judgment from either real outcome.
        bits={**ctx["state"].facts,**assignment}
        super().__init__([bits[k] for k in SITES],0,.055)
        self.done=dict(ctx["state"].facts)
        self.calls=ctx["receipt"]
        self.request_budget.limit=ctx["config"]["per_arm"]
        self.omit=set(omit)
        self.released=ctx["goal"]
        self.repeat=repeat
        self.cross_read=False
        self.available=ctx["held"]
        self.used_cross=False

    def request(self,prompt,data,images):
        response=super().request(prompt,data,images)
        if self.cross_read and len(self.requests)==1:
            ids=control.shown_ids(data)
            # Grant the strong immediate return a correct mixed answer only
            # if the exact held survey is attached. Never create an image.
            candidates=[name for name,b in zip(ids[:-1],images[:-1])
                        if sha256(b["data"]).hexdigest()==self.available["sha256"]]
            if len(candidates)!=1 or data["geometry"]["station"]!=self.released:
                raise ValueError("Immediate mixed reference lacked a real attachment")
            name=candidates[0]
            at=self.available["key"]
            self.done[at]=self.labels[at]
            self.answers[at]=name
            response["records"].append(record(at,self.labels[at],name))
            next_site=next(k for k in SITES if k not in self.done)
            response["action"]=dict(type="move",goal=next_site)
            self.used_cross=True
        packet=data.get("pending_surveys")
        if packet and len(self.requests)==1 and self.omit:
            for k in self.omit:
                del self.done[k]
                del self.answers[k]
            response["records"]=[r for r in response["records"] if r["object_id"] not in self.omit]
            response["action"]=dict(type="move",goal=next(k for k in SITES if k not in self.done))
        if self.repeat and packet and len(self.requests)==1:
            response["action"]=dict(type="move",goal=self.released,immediate=True)
        return response


def trial(ctx,assignment,mode="joint",*,omit=(),repeat=False):
    """The first change is made by Loop.reconsider on real held evidence."""
    c=deepcopy(ctx)
    state=c["state"]
    cfg=c["config"]
    opt=cfg["policy"]
    opt.update(joint_return=(mode not in ("separate","immediate-mixed")),pair_details=True,dispatch_clock=True)
    actor=Controlled(c,assignment,omit,repeat)
    actor.cross_read=mode=="immediate-mixed"
    goal=c["goal"]
    begin=monotonic()
    start=begin-(cfg["deadline"]-state.remaining)
    old=c["old"]
    if mode=="no-grant":
        old=replace(old,on_owed=False)
    if mode=="cancel":
        c["intent"]=replace(c["intent"],on_owed=False)
    if mode=="urgent":
        c["reply"]["action"]["immediate"]=True
    if mode=="slow":
        for row in c["costs"].prior["adjacent_surveys"]:
            row.update(duration=18.)
    if mode=="bad-pair":
        c["costs"].prior["adjacent_surveys"][0]["ok"]=False
    next_site=next(k for k in state.order if k not in state.facts and k!=state.at)
    with TemporaryDirectory() as td,patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="test")):
        root=Path(td)
        flight=Steps(root/"raw",c,next_site if mode=="refuse" else None)
        robot=control.RowRobot(flight,c["costs"].prior,cfg,root)
        robot.execution_deadline_monotonic=start+cfg["deadline"]
        robot.ledger=c["ledger"]
        robot.intent=c["intent"]
        robot.costs=c["costs"]
        # Direct stubs have neither a real travel nor a camera time.
        robot.costs.update=lambda *args,**kw:None
        robot.bind(actor)
        loop=control.Loop(robot,root,"flexed",cfg)
        loop.model=actor
        loop.step=c["receipt"]
        first=c["held"]
        loop.held=first,{**robot.snapshot(),"station":first["key"]}
        archive=[]
        for frame,view in c["memory"]:
            (root/(view["image_id"]+".jpg")).write_bytes(view["data"])
            write(root/(view["image_id"]+".json"),frame)
            archive.append(view)
        previous=list(robot.ledger.rows.values())
        evidence=[]
        for row in previous:
            label,value=next(iter(row["facts"].items()))
            name=row["evidence_image_id"]
            exposure=next(v for m,v in c["memory"] if v["image_id"]==name)
            evidence.append(dict(object=row["object_id"],field=label,value=value,photo=name,
                image_sha256=sha256(exposure["data"]).hexdigest(),available_monotonic=begin,
                valid_until_monotonic=start+cfg["deadline"]))
        changed=loop.reconsider(actor,old,c["opening"],c["at"],goal,c["reply"],state.images,c["packet"])
        if not changed:
            loop.archive()
            robot.move(goal)
        report,stats=run_agent(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],model=actor,
                trace=Timeline(root/"timeline.jsonl"),episode_started=start,step_offset=c["receipt"],
                prior_views=archive,prior_records=previous,prior_evidence=evidence,
                observe_next=loop.observe,released_views=loop.release,record_adapter=lambda v:v,
                decision_pipeline=loop.decide)
        log=lines(root/"scheduler.jsonl")
        entry=next((r for r in log if r["event"]=="arrival-choice"),{})
        query=actor.requests[0]
        pair=query.get("pending_surveys") or []
        keys=[v["station"] for v in pair]
        ids=[v["image_id"] for v in pair]
        if pair:
            meta=[read(root/(i+".json")) for i in ids]
            if (keys!=[state.at,next_site] or meta[0]["sha256"]!=first["sha256"] or
                  meta[0]["received"]>=meta[1]["camera_begin"] or
                  len(set(ids))!=2 or query["current_image_id"]!=ids[1] or
                  any(k!=v["key"] or digest(root/(i+".jpg"))!=v["sha256"] for v,k,i in zip(meta,keys,ids))):
                raise ValueError("The priced question was not actually issued")
        if (entry.get("selected")=="pair-later")!=bool(pair):
            raise ValueError("Schedule and request failed to agree")
        passed=(report["outcome"]=="accepted" and not robot.ledger.violations and not robot.ledger.conflict
                and flight.active=="H" and robot.ledger.permits("H") and goal in robot.ledger.facts
                and robot.ledger.facts==actor.done and set(SITES)|set(actor.queue)==set(robot.ledger.facts)
                and len(report["records"])==len(robot.ledger.facts) and stats["calls"]<=cfg["per_arm"])
        used={r["evidence_image_id"] for r in report["records"]}
        return dict(mode=mode,branch=assignment,omitted=list(omit),urgent_after=repeat,passed=passed,
            acted=changed,choice=entry.get("selected"),why=entry.get("why"),gain=entry.get("gain_s"),
            mixed=actor.used_cross,
            joint_request=keys,both_in_report=bool(ids) and set(ids)<=used,denials=flight.denials,
            first_query=query["geometry"]["station"],route=flight.route,sends=stats["calls"],
            later_delivery=goal in robot.ledger.facts,errors=robot.ledger.violations,
            overhead=entry.get("compute_s"),charged=len(report["records"]))


def price(ctx):
    state,goal,costs=ctx["state"],ctx["goal"],ctx["costs"]
    opt=ctx["config"]["policy"]
    readings=[]
    for i in range(16):
        costs.cache.clear()
        decision=return_pair.decide(state,goal,costs,opt)
        readings.append(decision)
    ms=[r["compute_s"]*1e3 for r in readings]
    stress=return_pair.decide(state,goal,costs,opt,additional_error=.001)
    return dict(through=ctx["receipt"],at=state.at,goal=goal,earlier=ctx["source"],
           original=recourse.decide(state,goal,costs,opt,"flexed"),first=readings[0],
           rejection=sum(r["selected"]!="pair-later" for r in readings),median_ms=median(ms),
           p95_ms=percentile(ms,.95),max_ms=max(ms),added_error=stress)


def study(root):
    results=[]
    for name in ("flexed","without-history"):
        c=frozen(root/name)
        scenarios=[path[2] for path in recourse.paths(c["state"])]
        ordinary=[trial(c,t,mode) for t in scenarios for mode in ("joint","separate")]
        mixed=[trial(c,t,"immediate-mixed") for t in scenarios]
        tests=[trial(c,scenarios[0],mode) for mode in ("urgent","cancel","no-grant","slow","bad-pair","refuse")]
        keys=tuple(scenarios[0])
        cases=[trial(c,t,omit=missing) for t in (scenarios[0],scenarios[-1])
               for missing in ((keys[0],),(keys[1],),keys[:2])]
        cases.append(trial(c,scenarios[0],repeat=True))
        results.append(dict(arm=name,forecast=price(c),choices=ordinary,mixed=mixed,checks=tests,repair=cases))
    return dict(tests=results,source=digest(Path(__file__)),implementation=digest(Path(control.__file__)),
                pricing=digest(Path(return_pair.__file__)),scope="Two real prefixes and synthetic continuation outcomes only. No actual mission times or new requests.")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("group",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    if a.out.exists():
        parser.error("No overwrite")
    x=study(a.group)
    write(a.out,x)
    for item in x["tests"]:
        print(item["arm"],item["forecast"]["first"].get("gain_s"),item["forecast"]["p95_ms"])
        for k in ("choices","mixed","checks","repair"):
            print(k,len(item[k]),"changed",sum(r["acted"] for r in item[k]),
                  "passed",sum(r["passed"] for r in item[k]))
