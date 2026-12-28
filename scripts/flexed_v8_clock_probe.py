"""Controlled timing interventions for actual, unmodified opening programs.

No replay of unobserved answers. The clock source is local to the event server.
"""
from collections import Counter
from functools import lru_cache
from math import isclose
from multiprocessing.util import Finalize
from unittest.mock import patch
from scripts import flexed_v8_slot_sources as source
from scripts import flexed_v8_chronology as chrono
from scripts.flexed_v8_chronology import trials as sim

CONDITIONS=("first","fourth","follow","repeated")
METHODS=("flexed","srdrone","typefly")
WORKER=None
EXTRA=sim.PHASES["long"][0]-sim.PHASES["ordinary"][0]


@lru_cache(None)
def timings():
    return source.audit()[0]


def clock(phase,task,questions,issued):
    width=len(questions)
    if width not in (1,2,4) or not all(q and q[0] in "SD" for q in questions):
        raise ValueError("Unpriced role")
    main=all(q.startswith("S") for q in questions)
    if not main and not all(q.startswith("D") for q in questions):
        raise ValueError("Mixed request is not priced")
    bounds=sim.PHASES["ordinary"]
    from scripts.flexed_v8_scalar_control import DUOS
    base=DUOS["ordinary"] if width==2 else bounds[:2] if width==1 else bounds[2:]
    primary=sum(site[0]=="S" for earlier in issued for site in earlier)
    follow=sum(site[0]=="D" for earlier in issued for site in earlier)
    if phase in CONDITIONS:
        hit=(main and (phase=="repeated" or phase=="first" and not primary or
               phase=="fourth" and primary+width==4) or not main and phase=="follow" and not follow)
        return base[0]+EXTRA*hit,base[1],int(hit)
    if phase=="ordinary":
        return base[0],base[1],0
    k,stream,merged=timings()[phase]
    if task!=k:
        raise ValueError("Different timing role")
    if not main:
        return base[0],base[1],0
    if width not in (1,4) or tuple(questions)!=source.PREFIX[primary:primary+width]:
        raise ValueError("Unsupported primary clock")
    service,write=merged if width==4 else stream[primary]
    return service,write,0


def driven(parent,task,phase,ticks):
    class Timed(parent):
        def request(self,prompt,data,images):
            self.input_sites=tuple(q["view"] for q in data.get("question_photos",()))
            try:
                return super().request(prompt,data,images)
            finally:
                self.input_sites=()
        def slot(self):
            if self.calls==1:
                return super().slot()
            group=tuple(getattr(self.dispatch_signal,"sites",())) or getattr(self,"input_sites",())
            if len(group)!=getattr(self.dispatch_signal,"width",1) or self.calls!=2+len(ticks):
                raise ValueError("No binding between submitted and timed images")
            d,u,h=clock(phase,task,group,[x[0] for x in ticks])
            previous=self.periods,self.duo
            self.periods=(d,u,d,u)
            self.duo=(d,u)
            start=self.env.now
            try:
                end=super().slot()
                if not isclose(end-start,d,abs_tol=1e-6) or self.submissions[self.calls]!=u:
                    raise ValueError("Wrong service span")
                ticks.append((group,d,u,h))
                return end
            finally:
                self.periods,self.duo=previous
    return Timed


def interpret(arm):
    global WORKER
    if arm=="typefly" and WORKER is None:
        WORKER=sim.engine()
        Finalize(None,WORKER.close,exitpriority=10)
    return WORKER if arm=="typefly" else None


def positions():
    return [job[:-2] for job in chrono.context(80)[2] if job[-2]=="ordinary"]


def tasks():
    pairs=timings()
    for j,p in enumerate(positions()):
        names=CONDITIONS+tuple(s for s,(t,_,_) in pairs.items() if t==p[0])
        for c,phase in enumerate(names):
            for i in range(len(METHODS)):
                yield p+(phase,METHODS[(i+c+j)%len(METHODS)])


def evaluate(job):
    task,mask,fixture,phase,method=job
    ticks=[]
    original=job[:3]+("ordinary",method)
    with patch.object(sim,"Camera",driven(sim.Camera,task,phase,ticks)), \
            patch.object(sim,"Instrument",driven(sim.Instrument,task,phase,ticks)):
        if method=="flexed":
            row=chrono.evaluate((80,"independent",original))
        else:
            row=sim.trial(original,interpret(method),table=sim.parameters(80))
    if row["actual_requests"] or sim.identity(row)!=original:
        raise ValueError("Changed archived identity")
    if row["complete"]:
        if ([list(q) for q,d,u,h in ticks]!=row["observed"] or len(ticks)+1!=row["calls"]
            or abs(6+sum(t[1] for t in ticks)-row["overlap"]-row["wait"]-row.get("cpu_hidden_ms",0)/1000)>2e-5):
            raise ValueError("Unreconciled journey")
    return dict(row,phase=phase,triggers=sum(t[-1] for t in ticks),clock_receipts=ticks)


if __name__=="__main__":
    for item in ((83,"0100",""),(85,"0001",""),(86,"0010","0101")):
        phase=next(k for k,v in timings().items() if item[0]==v[0])
        for m in METHODS:
            result=evaluate(item+(phase,m))
            print(item[0],m,result["complete"],result.get("reason"),result.get("observed"),
                  result["clock_receipts"][:1],flush=True)
