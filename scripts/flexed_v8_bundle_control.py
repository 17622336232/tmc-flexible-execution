"""Fixed programs, delivered claims and a post-receipt grouping intervention.

Only the synthetic camera and the verifier see the public test worlds.
Changing a fixture may affect the robot after its actual read, never before.
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json

from research.flexed_v8.dual_sensor import PairLedger,findings
from scripts.flexed_v8_mixed_compare import (execute,problem,PHASES,design,engine,
                                             Camera,Instrument,digest)
from scripts.flexed_v8_mixed_results import filled

LOCK="52411824b3a0bac17242479438b9cf46c09e9e9506a99a141d0472cf7f5bafc9"
FIXTURES=("0100","0101","0110","0111")
CAMPUS=(82,84,86)
RECHECK=(*CAMPUS,85)
ROWS=(81,83,87)


def reports(spec,mask,other,records):
    """A verifier, not the report generator and not a planning reward."""
    if len({v["object_id"] for v in records})!=len(records):
        raise ValueError("Duplicate fact")
    facts={v["object_id"]:v["facts"] for v in records}
    if len(facts)!=len({v["evidence_image_id"] for v in records}):
        raise ValueError("Reused across different stations")
    if getattr(spec,"pair_sources",False):
        names=list(spec.registry)
        if spec.single_target:
            i,j=names.index(spec.target),mask.index("1")
            names[i],names[j]=names[j],names[i]
        expected=[]
        for index,(s,d) in enumerate(zip(mask,other)):
            if s=="1" and (spec.single_target or d=="1"):
                expected.append(dict(asset_id=names[index],extinguisher_present=d=="1",
                               **({} if spec.single_target else dict(blocked=False))))
        b=PairLedger(("S1","S2","S3","S4"),"evaluation",schema=spec)
        b.rows={v["object_id"]:v for v in records}
        public=findings(b,dict(records=records))
        if b.outstanding or public!=sorted(expected,key=lambda v:v["asset_id"]):
            raise ValueError("A site was reported or dropped without its evidence")
        return len(public)
    expected={k for k,s in enumerate(mask,1) if s=="1"}
    if {int(k[1:]) for k in facts if k.startswith("D")}!=expected:
        raise ValueError("Missing or unreleased conditional view")
    if other:
        for i in expected:
            if facts["D%d"%i]["extinguisher_present"] is not (other[i-1]=="1"):
                raise ValueError("Wrong delivered fixture")
    return len(expected)


def sensor(parent,mask,other,check):
    class World(parent):
        def observation(self,k):
            if not other or k.startswith("S"):
                return super().observation(k)
            v=other[int(k[1:])-1]=="1"
            if getattr(self.schema,"pair_sources",False):
                return dict(fixture=dict(extinguisher_present=v,possible=self.schema.single_target or v))
            if self.schema.second!="extinguisher_present":
                raise ValueError("Changed sensor contract")
            return dict(extinguisher_present=v)

        def required(self,delivered,records):
            need=super().required(delivered,records)
            if other:
                check["reported"]=reports(self.schema,mask,other,records)
            counts=self.widths
            keys=[k for k,_ in self.asked]
            batches=[keys[sum(counts[:j]):sum(counts[:j+1])] for j in range(len(counts))]
            if sum(counts)!=len(keys) or len(keys)!=len(set(keys)):
                raise ValueError("Duplicate measurement")
            check.update(observed=batches,reviewed=True)
            return need
    return World


def one(p,mask,other,clock,arm,interp=None,*,duration=None):
    verified={}
    camera,instrument=(sensor(t,mask,other,verified) for t in (Camera,Instrument))
    r=execute(p,mask,clock,arm,interp,extra=dict(initial_pair=True),duration=duration,
              camera=camera,instrument=instrument)
    if r["complete"] and (not verified.get("reviewed") or
            r.get("asked",verified["observed"])!=verified["observed"] or
            arm.startswith("whole") and r["width"]!=4):
        raise ValueError("Missing post-delivery verification or displaced control")
    return dict(r,**verified)


def arms(n,p):
    if n in ROWS:
        return ("automatic",)
    result=("automatic","due","last","local")
    if n in CAMPUS:
        result+=tuple(p[3])
    if n==84:
        return result+("prefetch",)
    return result+("front","bundle","whole-initial","whole")


def jobs(params):
    if digest(Path("docs/FLEXED_V8_BUNDLE_PROTOCOL.md"))!=LOCK:
        raise ValueError("Protocol changed")
    support=design()
    for n in (*RECHECK,*ROWS):
        names=arms(n,params[n])
        pop=product(sorted(set(support[n])),FIXTURES if n in CAMPUS else ("",),PHASES)
        for i,(mask,second,clock) in enumerate(pop):
            for j in range(len(names)):
                yield n,mask,second,clock,names[(j+i)%len(names)]


def plans():
    cache=filled()
    return {n:problem(n,cache) for n in (*RECHECK,*ROWS)}


def run(path):
    params=plans()
    process=engine()
    count=0
    try:
        with path.open("x") as out:
            for n,mask,second,clock,arm in jobs(params):
                try:
                    data=one(params[n],mask,second,clock,arm,process)
                except (ValueError,RuntimeError,KeyError,AssertionError) as err:
                    data=dict(complete=False,mask=mask,phase=clock,error=type(err).__name__,
                              reason=str(err)[:200])
                print(json.dumps(dict(task=n,fixture=second,arm=arm,**data),allow_nan=False),file=out,flush=True)
                count+=1
                if count%400==0:
                    print("sealed",count,flush=True)
    finally:
        process.close()
    print("sealed",count,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("output",type=Path)
    run(p.parse_args().output)
