"""Post-submission age, retained sources and conservative clock sensitivity.

Local development histories only. An unset write is not an observed upload.
Switch only the credit that can be lost on a *future* such question. Hold
every historical duration and answer of the current question fixed.
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from unittest.mock import patch

from research.flexed_v8.conditional_choice import Calendar, reservation_basis, role, select
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import Costs
from research.flexed_v8.paired_choice import Plan,Window
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_material_protocol import EXECUTED_SHARED,controls,trial,files,history_path,OLDER,PAIRS,mission_costs


def samples(n):
    cfg=trial(n)
    files(cfg)
    ctrl=controls(cfg)
    schema=ctrl["inspection"]
    a=tuple("S%d"%i for i in range(1,5))
    b=tuple("D%d"%i for i in range(1,5))
    goals=dict(stations(cfg["transfer"]["scene"],4),H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
    costs=Costs(goals,mission_costs(cfg,dict(read(cfg["history"]),two_views=read(history_path(cfg)),series=read(PAIRS))))
    dual=getattr(schema,"pair_sources",False)
    filt=(("blocked",False),("extinguisher_present",True)) if dual else ()
    # Every already resolved positive either has a real secondary in this
    # synthetic prefix or is still due in the delayed order. A collective
    # result is unknown until the entire row has returned.
    for reverse in (False,True):
        plan=Plan(a,b[::-1] if reverse else b,False,False,True,True,True,False,
                  filt,"counterfactual",schema.collective,not dual)
        for idx in range(4):
            for on,delay in ((False,False),(True,False),(True,True)):
                if (idx==0 or schema.collective) and (on or delay):
                    continue
                facts={k:on for k in a[:idx]}
                if on and not delay:
                    facts.update({k:True for k in b[:idx]})
                if plan.next(facts,delay)!=(a[idx],):
                    raise ValueError("Illegal probe")
                local=dual or getattr(schema,"precollect",False)
                allowed=(a+b if dual else a+tuple(k for k in b[:idx] if on)
                         +(b[idx:idx+1] if local else ()))
                for after in ((False,True) if local else (False,)):
                    retained=(b[idx],) if after else ()
                    if after and b[idx] not in allowed:
                        raise ValueError("Missing local grant")
                    for t in (0.,2.) if not after else (2.,4.):
                        age=t+(1.2 if history_path(cfg)==OLDER else 0.)
                        frame=Window(b[idx] if after else a[idx],690.-idx*25-age,
                                     230.-idx*14,13-len(facts),True)
                        key=dict(group=n,front=idx+1,reverse=reverse,prior=on,delayed=delay,held=after,age=age)
                        yield key,(plan,dict(facts),delay,frame,schema,costs,ctrl["policy"],age,allowed),retained


def sweep(groups=EXECUTED_SHARED):
    transfer=Calendar.transferable
    def zero(self,pose,sources,tail,successors):
        if tail:
            job=role(self.plan,self.schema,tail[0]),len(tail[0])
            if reservation_basis(self.costs.prior.get("two_views",()),*job,self.options):
                return 0.
        return transfer(self,pose,sources,tail,successors)
    for n in groups:
        for key,args,stored in samples(n):
            outcomes=[]
            for reuse,policy in ((True,transfer),(False,transfer),(True,zero)):
                opt=dict(args[6],reuse_intervals=reuse)
                with patch.object(Calendar,"transferable",policy):
                    q=select(*args[:6],opt,*args[7:],stored=stored,until=float("inf"))
                outcomes.append(q)
            times=[v.pop("compute_s")*1000 for v in outcomes]
            if outcomes[0]!=outcomes[1]:
                raise ValueError("Different interval price or action "+str(key))
            yield dict(**key,reuse_ms=times[0],uncached_ms=times[1],choice=outcomes[0]["selected"],
                       zero_choice=outcomes[2]["selected"],why=outcomes[0]["why"],
                       quotes=outcomes[0]["scores"],zero=outcomes[2]["scores"])


def summary(data):
    from collections import Counter
    for n in sorted(set(x["group"] for x in data)):
        cells=[x for x in data if x["group"]==n]
        print(n,len(cells),"held",sum(r["held"] for r in cells),
              "ms>40",sum(r["reuse_ms"]>=40 for r in cells),
              "quotes",sum(r["quotes"]!=r["zero"] for r in cells),
              "decisions",dict(Counter((r["choice"],r["zero_choice"]) for r in cells
                                       if r["choice"]!=r["zero_choice"])))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("file",type=Path)
    args=ap.parse_args()
    output=list(sweep())
    write(args.file,output)
    summary(output)
