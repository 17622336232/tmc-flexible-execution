"""Archived natural references and the original two program interpreters."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
import json
from scripts.flexed_v8_custody_control import (setup,visible,CASES,controls,trial,live,sensor,
                                              entry,root,read,digest,lines,verified_exposures)
from scripts.flexed_v8_retained_record import NEGATIVE,SELECTED,save
from scripts.flexed_v8_program_control import Instrument,paper
from scripts.flexed_v8_width_control import engine

PAPERS=("srdrone","typefly")


def factual():
    for n,m in product((NEGATIVE,)+CASES,("original",*PAPERS,"flexed")):
        base=root(n)/m
        hashes=read(base/"digests.json")
        for k in ("grade.json","start.json","private/robot/model_calls.jsonl"):
            if digest(base/k)!=hashes[k]:
                raise ValueError("Changed reference")
        if read(base/"start.json")["registration"]!=digest(root(n)/"registration.json"):
            raise ValueError("Changed user contract")
        submitted=lines(base/"private/robot/model_calls.jsonl")
        v=read(base/"grade.json")
        if (v["sends"]!=len(submitted) or not all(q["model"]=="gpt-6.1-terra" and
                    q["reasoning_effort"]=="medium" for q in submitted)):
            raise ValueError("Incorrect declaration")
        yield dict(group=n,main=n in SELECTED,method=m,status=v["strict"],
                   elapsed=v["elapsed_s"],capped=v["restricted_s"],motion=v.get("movement_s"),
                   wait=v.get("wait_s"),requests=v["sends"],failures=len(v["failures"]))


def assignment(n,m):
    return entry(n,m,protocol=live.study if n>=81 else trial)


def controlled(n,s,t,m,interpreter):
    cfg,h,_,times=setup(n)
    mask=visible(n)+str(s)
    other="0111" if cfg["transfer"]["scene"]=="campus" else ""
    states={}
    class Traced(sensor(Instrument,mask,other,states)):
        def required(self,delivery,records):
            out=super().required(delivery,records)
            states["exposures"]=len(verified_exposures(self.env,delivery,self.asked))
            return out
    def rules(current):
        options=(live.controls if n>=81 else controls)(current)
        options["policy"].update(verify_observation_claims=True)
        return options
    cal=live.Calendar(times,cfg["transfer"]["scene"])
    r=paper(n,m,tuple(v=="1" for v in mask),t,assignment(n,m),interpreter,h,None,
            install=cal.install,protocol=live.study if n>=81 else trial,
            instrument=Traced,rules=rules)
    if r["complete"] and (not states["reviewed"] or len(set(sum(states["observed"],[])))!=
                         states["exposures"] or r["calls"]>14 or r["elapsed"]>720):
        raise ValueError("Unproven or incomplete program report")
    return dict(r,**states,thin=cal.stats["sparse"],missing=cal.stats["fallbacks"])


def jobs():
    return product(CASES,(0,1),live.PHASES,PAPERS)


def key(r):
    return r["task"],r["sign"],r["phase"],r["arm"]


def run(path,resume):
    first=lines(path) if resume else []
    expected=list(jobs())
    if [key(v) for v in first]!=expected[:len(first)]:
        raise ValueError("Different control schedule")
    if len(first)<len(expected):
        client=engine()
        try:
            with path.open("a" if resume else "x") as f:
                for n,s,t,m in expected[len(first):]:
                    try:
                        row=controlled(n,s,t,m,client)
                    except (RuntimeError,KeyError,AssertionError,ValueError,TimeoutError) as exc:
                        row=dict(complete=False,error=type(exc).__name__,reason=str(exc)[:100])
                    print(json.dumps(dict(row,task=n,sign=s,phase=t,arm=m,actual_requests=0),
                                     allow_nan=False),file=f,flush=True)
        finally:
            client.close()
    rows=lines(path)
    print(len(rows),digest(path),Counter((r["arm"],r["complete"],r.get("reason")) for r in rows))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    rows=list(factual())
    save(args.path.with_suffix(""),"NATURAL",rows)
    run(args.path,args.resume)
