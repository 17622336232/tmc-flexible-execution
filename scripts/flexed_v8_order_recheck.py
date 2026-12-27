"""A second, explicit whole-row request against identical authorized photos.

The old no-repeat instrument and original tests remain unchanged. Simulate
a second *complete* submission, with a distinct issue/return, on the same
four frames. Its latency is charged, not collapsed into a free cache hit.
"""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
import json

from scripts.flexed_v8_program_order import (config,entry,lines,digest,key,classify,
    order,engine,problem,filled,Instrument,execute,save,SITES,Counter)

SEALED="273c65e86eba492c1e0cb5a65d30112aa309a0a7f5f438f83f356b1fd2f4965a"


def duplicate(log):
    class Repeat(Instrument):
        def request(self,prompt,data,images):
            q=data["question_photos"]
            views=[u["view"] for u in q]
            ids=[u["image_id"] for u in q]
            tag=dict(views=views,ids=ids,slot=self.calls+1)
            if set(views)&self.accepted.keys():
                if (views!=list(SITES) or len(log)!=1 or log[0]["views"]!=views
                        or log[0]["ids"]!=ids or self.calls!=2 or not self.schema.collective
                        or set(self.accepted)!=set(views)):
                    raise ValueError("Only an explicit repeat on identical primary evidence")
                # Scope the uniqueness constraint to this new request.
                # Keep the real ledger, simulator, submission counters,
                # deadlines and the list of UNIQUE delivered photos.
                reader=copy(self)
                reader.accepted={}
                reader.asked=[]
                reader.widths=[]
                ans=Instrument.request(reader,prompt,data,images)
                if (reader.asked!=self.asked or ans!=log[0]["answer"] or
                        reader.widths!=[4] or reader.calls!=self.calls+1
                        or self.starts[reader.calls]<self.ends[self.calls]):
                    raise ValueError("Mismatch or an unaccounted second reading")
                self.accepted.update(reader.accepted)
                self.calls=reader.calls
                self.wall_seconds=reader.wall_seconds
            else:
                ans=super().request(prompt,data,images)
            tag.update(answer=ans,elapsed=self.ends[self.calls]-self.starts[self.calls])
            log.append(tag)
            return ans

        def required(self,delivered,records):
            if len(log)+1!=self.calls or [x["slot"] for x in log]!=list(range(2,self.calls+1)):
                raise ValueError("Unbilled read")
            return super().required(delivered,records)
    return Repeat


def inspect_program(job,example,interpreter):
    k,n,arm,mask,fixture=job
    log=[]
    if fixture:
        raise ValueError("Unregistered camera")
    proposal=entry(n,arm,protocol=config)
    q=dict(template=k,task=n,arm=arm,signal=mask,fixture=fixture,actual_requests=0)
    try:
        v=execute((*example[:3],{arm:proposal}),mask,"ordinary",arm,interpreter,
                  instrument=duplicate(log))
        issued=[r["views"] for r in log]
        orderings=[a for a in ("batch-asc","batch-desc") if issued==[list(SITES)]+order(a,mask)]
        ok=bool(v["complete"] and orderings and not v["missing"] and not v["thin"] and
             v["legs"][-1]=="H" and len(log)+1==v["calls"] and log[1]["elapsed"]>0)
        return dict(q,ok=ok,extra_seconds=log[1]["elapsed"],asked=issued,
                   calls=v["calls"],directions=orderings,kind="ok" if ok else "other")
    except (ValueError,AssertionError,RuntimeError,KeyError,IndexError,TimeoutError) as e:
        return dict(q,ok=False,kind=type(e).__name__,error=str(e)[:120])


def original(file):
    if digest(file)!=SEALED:
        raise ValueError("Different first instrument")
    cases=lines(file)
    roles=classify(cases)
    todo=[key(v) for v in cases if not v["checked"]]
    if any(v["asked"]!=[list(SITES)]*2 for v in cases if not v["checked"]):
        raise ValueError("Other trigger of a guard")
    return roles,todo


def combine(file,results):
    roles,todo=original(file)
    if list(map(key,results))!=todo or any(x["actual_requests"] for x in results):
        raise ValueError("Missing prior exceptions")
    for meta in roles:
        rows=[v for v in results if v["task"]==meta["task"] and v["arm"]==meta["arm"]]
        support=set(("batch-asc","batch-desc"))
        for row in rows:
            support.intersection_update(row.get("directions",()))
        if rows and len(rows)==meta["cases"] and all(x["ok"] for x in rows) and len(support)==1:
            meta.update(policy="repeat-"+next(iter(support)))
        yield dict(meta,supplement=len(rows),accepted=sum(x["ok"] for x in rows),
                charged=sum(x.get("extra_seconds",0.) for x in rows))


def run(home):
    sealed=home/"policy01.jsonl"
    _,todo=original(sealed)
    path=home/"repeat01.jsonl"
    if not path.is_file():
        cache=filled()
        engine1=engine()
        try:
            tasks={k:problem(k,cache) for k in sorted(set(x[0] for x in todo))}
            with path.open("x") as out:
                for j in todo:
                    print(json.dumps(inspect_program(j,tasks[j[0]],engine1),allow_nan=False),
                      file=out,flush=True)
        finally:
            engine1.close()
    results=lines(path)
    roles=list(combine(sealed,results))
    save(home/"repeat01","ROLES",roles)
    print(len(results),digest(path),Counter(x["kind"] for x in results),Counter(r["policy"] for r in roles))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("home",type=Path)
    run(p.parse_args().home)
