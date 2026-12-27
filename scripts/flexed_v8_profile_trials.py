"""Common scalar camera, same start, actual native program in matched environments."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import json

from research.flexed_v8 import paired_support
from scripts import flexed_v8_integrated_trials as t
from scripts.flexed_v8_reader_profile import prepared,profile,digest,quote
from scripts.flexed_v8_connected_flights import admitted,SITES
from scripts.flexed_v8_integrated import save
from scripts.flexed_v8_design_support import population

PROTOCOL="ff1dc5b06e4628540be474fd5cc738382c930d20262c8389218a314f01eda3bc"
LABELS=("legacy","flexed","srdrone","typefly","reverse-srdrone","reverse-typefly")
FOCUS=(81,83,87)


@lru_cache(None)
def tables():
    if digest(Path("docs/FLEXED_V8_PROFILE_MISSIONS.md"))!=PROTOCOL:
        raise ValueError("Changed experiment")
    tables={}
    tapes={}
    for panel in profile()["series"]:
        if panel["field"]!="box_count":
            continue
        single,group=panel["each"][0],panel["together"][0]
        if single["values"]!=group["values"] or tuple(panel["order"])!=SITES:
            raise ValueError("Inconsistent counts")
        times={(k,):(dur,up) for k,dur,up in zip(SITES,single["duration"],single["write_s"])}
        times[SITES]=group["duration"][0],group["write_s"][0]
        tapes[int(panel["block"].split("-")[1])]=(tuple(single["values"]),times)
    if len(tapes)!=4:
        raise ValueError("No matching series")
    for n,(cfg,menu,offer,cal,stops,papers) in prepared(87,True).items():
        if n in FOCUS:
            tables[n]=cfg,dict(menu,legacy=menu["flexed"]),offer,cal,stops,papers
    return tables,tapes


def jobs():
    settings,tapes=tables()
    for n in FOCUS:
        spec=settings[n][1]["flexed"].settings["inspection"]
        arms=LABELS[:2]+tuple(a for a in LABELS[2:] if a in settings[n][5])
        positions=[(m,q,0) for m in sorted(set(population(n))) for q in t.PHASES]
        positions.extend((admitted(spec,values),"ordinary",i) for i,(values,_) in tapes.items())
        for j,(m,q,i) in enumerate(positions):
            for k in range(len(arms)):
                yield n,m,q,i,arms[(k+j)%len(arms)]


def camera(parent,tape,log):
    class Exposure(parent):
        current=()
        recent={}
        def observation(self,k):
            if tape and k in SITES:
                return {self.schema.name(k):tape[0][SITES.index(k)]}
            return super().observation(k)
        def request(self,prompt,data,images):
            qs=data.get("question_photos",())
            self.current=tuple(q["view"] for q in qs)
            if qs and "instrument" not in data:
                raise ValueError("Another camera entered this comparison")
            try:
                reply=super().request(prompt,data,images)
                if qs:
                    if self.recent[self.calls]!=self.current:
                        raise ValueError("Different reserved and dispatched sites")
                    log.append((self.current,self.ends[self.calls]-self.starts[self.calls]))
                return reply
            finally:
                self.current=()
        def slot(self):
            if self.calls==1:
                return super().slot()
            sites=tuple(getattr(self.dispatch_signal,"sites",None) or self.current)
            self.recent[self.calls]=sites
            saved=self.periods
            if tape and any(k in SITES for k in sites):
                duration,write=tape[1][sites]
                self.periods=(duration,write,duration,write)
            try:
                return super().slot()
            finally:
                self.periods=saved
    return Exposure


def execute(job,engine):
    n,m,q,i,a=job
    table,tapes=tables()
    tape=tapes.get(i)
    log=[]
    with ExitStack() as stack:
        if a=="legacy":
            stack.enter_context(patch.object(paired_support,"align_primary",lambda prior,*_:prior))
        for key in ("Camera","Instrument"):
            stack.enter_context(patch.object(t,key,camera(getattr(t,key),tape,log)))
        r=t.trial((n,m,"",q,a),engine,table=table)
    r.update(tape=i,verified_camera=len(log))
    if r["complete"]:
        if ([list(k) for k,_ in log]!=r["observed"] or len(log)+1!=r["calls"] or
            (a in ("legacy","flexed") and r["width"]!=(4 if a=="legacy" else 1))):
            raise ValueError("Unsupported intervention")
        if tape and any(abs(dt-tape[1][sites][0])>1.e-6 for sites,dt in log if sites[0] in SITES):
            raise ValueError("Replaced calendar changed")
    return r


def identity(r):
    return r["task"],r["mask"],r["phase"],r["tape"],r["arm"]


def run(path,resume):
    schedule=list(jobs())
    previous=t.lines(path) if resume else []
    if [identity(v) for v in previous]!=schedule[:len(previous)]:
        raise ValueError("Different observed prefix")
    print("positions",len(schedule),"completed",len(previous),flush=True)
    if len(previous)<len(schedule):
        tool=t.engine()
        try:
            with path.open("a" if resume else "x") as out:
                for j,job in enumerate(schedule[len(previous):],len(previous)+1):
                    row=execute(job,tool)
                    print(json.dumps(row,allow_nan=False),file=out,flush=True)
                    if not j%250:
                        print("checked",j,flush=True)
        finally:
            tool.close()
    rows=t.lines(path)
    print(digest(path),Counter((r["arm"],r["complete"]) for r in rows),
        Counter(r["reason"] for r in rows if not r["complete"]).most_common(4),
        "unknown",sum(r.get("missing",0)+r.get("thin",0) for r in rows),
        "limits",sum(r.get("clipped",0) for r in rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    run(a.path,a.resume)
