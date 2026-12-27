"""Full controller + paper interpreters in matched clock environments."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from math import fsum,isfinite
from pathlib import Path
from unittest.mock import patch
import json

from research.flexed_v8.panel_timing import historical_pairs
from research.flexed_v8.program_evidence import release
from scripts.flexed_v8_connected import (trained,ACTIVE,current,digest,controls,study,filled,
                                           index,SimulatedOpening,contrast)
from scripts.flexed_v8_history_flow import installed
from scripts.flexed_v8_bundle_control import execute,sensor,Camera,Instrument,engine,PHASES
from scripts.flexed_v8_stage_bank import root,lines,ARM
from scripts.flexed_v8_design_support import population

PROTOCOL="3d1f328cba196498eb149f3afeb11a13fc6650dc8ad7ddf30d089a8a34766735"
TASKS=(81,83,87)
ARMS=("old","connected","srdrone","typefly","reverse-srdrone")
SITES=("S1","S2","S3","S4")


def lookup(n,y,views):
    """Bind a complete matched prefix to the actual local preparation clock."""
    found=[]
    for arm in ARM:
        jobs=lines(root(n)/arm/"private/robot/model_calls.jsonl")[1:len(views)+1]
        if len(jobs)!=len(views):
            continue
        a=tuple(tuple(q["view"] for q in j["input"].get("question_photos",())) for j in jobs)
        spans=[j["return_monotonic_seconds"]-j["dispatched_monotonic_seconds"] for j in jobs]
        if a!=views or spans!=y["duration"]:
            continue
        if [j["connection_phase_seconds"]["submitted"] for j in jobs]!=y["write_s"]:
            raise ValueError("Changed write time")
        each={}
        for k,t,s,j in zip(views,spans,y["write_s"],jobs):
            overhead=j["preparation_seconds"]
            if not overhead or any(not isfinite(u) or u<0 for u in overhead.values()):
                raise ValueError("Missing preparation")
            extra=fsum(overhead.values())
            each[k]=(t+extra,s+extra)
        found.append(each)
    if len(found)!=1:
        raise ValueError("No unique first measurement clock")
    return found[0]


def archived(bank):
    pairs,check=historical_pairs(bank["first_streams"]["series"],"box_count",4,uniform=True)
    if check["blocks"]!=4 or check["incomplete_reference"]!=1:
        raise ValueError("Changed comparison")
    seen={}
    for label,a,b,w in pairs:
        n=index(label)
        if a["status"]!="complete":
            if a["status"]!="timeout" or n!=3:
                raise ValueError("Unpriced new failure")
            continue
        if a["values"]!=b["values"] or len(a["values"])!=4:
            raise ValueError("No shared values")
        branch=seen.setdefault(n,dict(counts=a["values"],pairs=[]))
        if branch["counts"]!=a["values"]:
            raise ValueError("Different paired worlds")
        times=lookup(n,a,tuple((s,) for s in SITES))
        times.update(lookup(n,b,(SITES,)))
        branch["pairs"].append((w,times))
    return seen


def admitted(spec,counts):
    if len(counts)!=4 or not all(spec.name(k)=="box_count" and
                              type(x) is int and x>=0 for k,x in zip(SITES,counts)):
        raise ValueError("Four camera counts required")
    values=dict(zip(SITES,counts))
    required=release(spec,SITES,values)
    return "".join(str(int(k in required)) for k in SITES)


@lru_cache(None)
def setup():
    if digest(Path("docs/FLEXED_V8_CONNECTED_FLIGHTS.md"))!=PROTOCOL:
        raise ValueError("Changed program comparison")
    cfg=filled()
    cfg[0]=trained(87)[0]
    tapes=archived(cfg[0])
    out={}
    for n in TASKS:
        x=current(n)
        a=contrast(n,cfg[0],cfg[1])
        b=contrast(n,cfg[0],cfg[1],x)
        if a["width"]!=1 or b["width"]!=4:
            raise ValueError("Unchanged decision")
        src,stops,opts,p=installed(n,cfg)
        if not set(ARMS[2:])<=set(p):
            raise ValueError("Missing paper program")
        out[n]=(src,stops,dict(opts,**ACTIVE),p),x
    return out,tapes


def jobs():
    models,tapes=setup()
    for n in TASKS:
        weights=Counter(population(n))
        total=sum(weights.values())
        slots=[(m,t,0,0,weights[m]/total/len(PHASES)) for m in sorted(weights) for t in PHASES]
        spec=controls(study(n))["inspection"]
        for i,v in tapes.items():
            mask=admitted(spec,v["counts"])
            if mask not in weights or abs(fsum(p for p,_ in v["pairs"])-1)>1.e-7:
                raise ValueError("Different release support")
            for j,(p,_) in enumerate(v["pairs"]):
                slots.append((mask,"ordinary",i,j,p/(1+len(tapes))))
        for j,slot in enumerate(slots):
            for k in range(len(ARMS)):
                yield (n,)+slot+(ARMS[(j+k)%len(ARMS)],)


def device(base,tape,x,record):
    """Causal camera. The policy cannot inspect this actuator's stimulus.

    Consecutive S clocks are conditioned on their actual prefix. Never move
    an S timing across a different history or past a D insertion.
    """
    class Attached(base):
        simulated_opening=SimulatedOpening(x)
        current=None
        prefix=()
        broken=False

        def observation(self,k):
            if tape and k in SITES:
                return {self.schema.name(k):tape[0][SITES.index(k)]}
            return super().observation(k)

        def request(self,prompt,data,images):
            self.current=tuple(k["view"] for k in data.get("question_photos",()))
            try:
                reply=super().request(prompt,data,images)
                if self.current!=record[-1]["group"]:
                    raise ValueError("Mismatched timing")
                if record[-1]["reused"]:
                    previous=tuple(r["object_id"] for r in data.get("records",()))
                    wanted=self.prefix[:-len(self.current)]
                    if (previous!=wanted or self.current!=tuple(
                            q["view"] for q in data["question_photos"]) or
                            data["current_image_id"]!=data["question_photos"][-1]["image_id"]):
                        raise ValueError("Non-comparable visible history")
                return reply
            finally:
                self.current=None

        def slot(self):
            if self.calls==1:
                return super().slot()
            sites=tuple(getattr(self.dispatch_signal,"sites",()) or self.current or ())
            if not sites:
                raise ValueError("Missing current site")
            width=len(sites)
            comparable=not self.broken and (self.prefix+sites==SITES[:len(self.prefix)+width]
                                    and (width==1 or not self.prefix and sites==SITES))
            reuse=bool(tape and comparable)
            if not comparable:
                self.broken=True
            if comparable:
                self.prefix+=sites
            saved=self.periods
            if reuse:
                dur,write=tape[1][sites]
                self.periods=(dur,write,dur,write)
            try:
                t=super().slot()
                record.append(dict(group=sites,reused=reuse,submitted=self.submissions[self.calls],
                                   total=t-self.starts[self.calls]))
                return t
            finally:
                self.periods=saved
    return Attached


def execute_job(job,interp):
    n,m,t,i,j,w,arm=job
    models,tapes=setup()
    params,x=models[n]
    tape=(tapes[i]["counts"],tapes[i]["pairs"][j][1]) if i else None
    log=[]
    audit={}
    telemetry={}
    def capture(stack,robot):
        real=robot.log
        def note(kind,**info):
            if kind=="connection-observation":
                telemetry.update(opening=info["observed"],read_ms=1000*info["compute_s"])
            if info.get("stage")=="grouping":
                telemetry.update(quoted=info["selected"],quote_ms=1000*info["compute_s"],
                                 why=info.get("why"),forecast=info.get("connection",{}))
            return real(kind,**info)
        stack.enter_context(patch.object(robot,"log",note))
    try:
        camera,instrument=(device(sensor(q,m,"",audit),tape,x,log) for q in (Camera,Instrument))
        method=arm if arm in ARMS[2:] else "automatic"
        answer=execute(params,m,t,method,interp,camera=camera,instrument=instrument,
               extra=dict(initial_pair=True,connection_history=arm=="connected"),install=capture)
        if arm=="connected" and telemetry.get("opening")!=x:
            raise ValueError("Time of first reply absent")
        if answer["complete"] and (not audit.get("reviewed") or
            len(log)+1!=answer["calls"] or len(log)!=len(audit["observed"]) or
            answer["legs"][-1]!="H" or answer["elapsed"]>720. or answer["travel"]>240.
            or answer["calls"]>14):
            raise ValueError("Incomplete execution")
    except (AssertionError,ValueError,KeyError,IndexError,RuntimeError,TimeoutError) as ex:
        answer=dict(complete=False,kind=type(ex).__name__,error=str(ex)[:160])
    answer.update(audit)
    answer.update(task=n,mask=m,phase=t,series=i,pair=j,weight=w,arm=arm,telemetry=telemetry,
                  issued=log,actual_requests=0)
    return answer


def identity(row):
    return tuple(row[k] for k in ("task","mask","phase","series","pair","weight","arm"))


def run(path,resume):
    path.parent.mkdir(parents=True,exist_ok=True)
    listing=list(jobs())
    old=lines(path) if resume else []
    if [identity(r) for r in old]!=listing[:len(old)] or len(set(listing))!=len(listing):
        raise ValueError("Changed execution order")
    print("positions",len(listing),"earlier",len(old),flush=True)
    if len(old)<len(listing):
        service=engine()
        try:
            with path.open("a" if resume else "x") as f:
                for job in listing[len(old):]:
                    r=execute_job(job,service)
                    print(json.dumps(r,allow_nan=False),file=f,flush=True)
        finally:
            service.close()
    result=lines(path)
    print(digest(path),Counter((x["arm"],x["complete"]) for x in result))
    print("issues",Counter(v.get("error",v.get("kind")) for v in result if not v["complete"]))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.path,args.resume)
