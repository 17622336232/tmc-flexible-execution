"""Post-grant reserve versus independent discrete-event completion schedules."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product,combinations_with_replacement
from pathlib import Path

from research.flexed_v8 import frontier_batches as widths
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import State
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_sweep_clocks import brute
from scripts.flexed_v8_diagnostics import write


def chronology(through):
    rows=[]
    for i in range(1,through+1):
        root=BASE/("row-dev%02d"%i)
        cfg=read(root/"registration.json")["config"]
        if not cfg["policy"].get("reconsider_owed"):
            continue
        for arm in cfg["order"]:
            if arm in ("typefly","srdrone","original","common"):
                continue
            ep=root/arm
            f=ep/"private/robot/scheduler.jsonl"
            events=[]
            if f.is_file():
                if digest(f)!=read(ep/"digests.json")["private/robot/scheduler.jsonl"]:
                    raise ValueError("Changed authorization history")
                events=lines(f)
            updates=[e for e in events if e["event"]=="work-update"]
            received=next((e["call"] for e in updates if e.get("on_owed")),0)
            rows.append(dict(group=root.name,method=arm,observed=len(updates),first=received))
    return rows


def trials(opt,order):
    """A known positive can be paid or owed. New S statuses remain unknown."""
    n=len(order)
    for known in range(1,n-1):
        earlier=order[:known]
        pending=order[known:]
        for flags in product(("no","unread","done"),repeat=known):
            settled={"D"+k[1:]:k+"-test-id" for k,z in zip(earlier,flags) if z=="done"}
            facts={k:f!="no" for k,f in zip(earlier,flags)}
            s=State(order,dict(facts,**settled),pending[0],0.,710.-10.*known,
                    13-known-len(settled),3,235.-5.*known)
            proofs=widths.catalogue(s,opt)
            if len(proofs)!=len(list(widths.plans(len(pending)))):
                raise ValueError("Missing suffix")
            cases=failed=mismatch=0
            failure=None
            for p in proofs:
                w=tuple(map(len,p["packets"]))
                actual=[0,0,0]
                for bits in product((False,True),repeat=len(pending)):
                    positive=[k for k,v in {**facts,**dict(zip(pending,bits))}.items() if v]
                    fields=pending+tuple("D"+k[1:] for k in positive if "D"+k[1:] not in settled)
                    for losses in range(4):
                        for missing in combinations_with_replacement(fields,losses):
                            clocks=brute(order,positive,missing,opt,widths=w,confirmed=earlier,settled=settled)
                            cases+=1
                            actual=list(map(max,actual,clocks))
                            if any(x>p[k]+1e-6 for x,k in zip(clocks,("seconds","motion","sends"))):
                                failed+=1
                                if not failure:
                                    failure=dict(width=w,failed=missing,positive=positive,clocks=clocks,proof=p)
                oracle=actual[0]<s.remaining and actual[1]<s.motion_left and actual[2]<=s.sends
                mismatch+=int(oracle!=p["ok"])
            yield dict(first=order[0],count=n,known=flags,costs=len(proofs),cases=cases,
                       undercharged=failed,mismatches=mismatch,example=failure)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--through",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    opt=dict(read("config/flexed_v8_mobile_15.json")["policy"],resume_width=True)
    grants=chronology(args.through)
    print("First authority",Counter(q["first"] if q["observed"] else "-" for q in grants),flush=True)
    jobs=[]
    for n in range(3,7):
        order=tuple("S"+str(i+1) for i in range(n))
        for route in (order,order[::-1]):
            jobs.extend(trials(opt,route))
    totals={k:sum(r[k] for r in jobs) for k in ("costs","cases","undercharged","mismatches")}
    write(args.out,dict(script=digest(Path(__file__)),code=digest(Path(widths.__file__)),
          truth="Synthetic cases only. Earlier registered answers and all unpaid observations separated.",
          grants=grants,summary=totals,reserves=jobs))
    print(totals)
