"""Compare complete causal tails with the exact attainable order statistics.

No field is admitted on a pending question. Synthetic completions below
are used by the checker *after* conditional paths have been built.
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean

from research.flexed_v8.observed_work import condition
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.paired_choice import Plan,Window
from research.flexed_v8.conditional_choice import reserve,Prefix
from research.flexed_v8.dual_sensor import opposite
from scripts.flexed_v8_material_ablation import BodyClock
from scripts.flexed_v8_field_protocol import study,controls
from scripts.flexed_v8_context_measure import save

SITES=("S1","S2","S3","S4")
DETAILS=tuple(map(opposite,SITES))


def witness(book,k,results):
    pic="bound-"+k
    payload=dict(records=[dict(object_id=k,evidence_image_id=pic,facts=results)])
    shown={pic:dict(key=k,epoch=book.epoch,camera_begin=1.,received=2.,sha256="synthetic")}
    if book.accept(payload,shown,3.)!=[k]:
        raise ValueError("Did not accept synthetic receipt")


def instance(n,prefix):
    setup=controls(study(n))
    initial=Plan(SITES,DETAILS,False,False,True,True,True,False,(),"v",collective=True,gated=True)
    book=Ledger(SITES,"v",schema=setup["inspection"])
    for k,value in zip(SITES,prefix):
        witness(book,k,dict(box_count=value))
    if any(book.permits(k) for k in DETAILS):
        raise ValueError("Partial survey yielded a release")
    return setup["policy"],initial,condition(initial,book),book


def possible(prefix,op):
    # Use 0 through max+1 to witness every ranking of the unresolved sites
    # relative to the existing counts, including an unseen new leader.
    choices=range(max(prefix,default=0)+2)
    out=set()
    for suffix in product(choices,repeat=4-len(prefix)):
        results=prefix+suffix
        leader=op(results)
        out.add(tuple(k for k,v in zip(DETAILS,results) if v==leader))
    return out


def inspect(n,prefix,program):
    settings,ordinary,narrow,book=instance(n,prefix)
    k=len(prefix)
    frame=Window(SITES[k],510.,180.,11,True,True)
    geometry=BodyClock(None,"warehouse").goals
    facts=book.facts
    def routes(p):
        return {p.route(facts,w,False) for w in p.active_bits(facts)}
    all_paths=routes(ordinary)
    reachable=routes(narrow)
    seen={tuple(v[0] for v in seq[4-k:]) for seq in reachable}
    if (not reachable<=all_paths or len(seen)!=len(reachable)
            or any(path[:4-k]!=tuple((x,) for x in SITES[k:]) for path in reachable)
            or seen!=possible(prefix,max if n==81 else min)):
        raise ValueError("Unsafe shrink or missing attainable tied outcome")
    before,after=[reserve(p,frame,geometry,settings,program) for p in (all_paths,reachable)]
    if (before["ok"] and not after["ok"] or
            any(before[x]<after[x] for x in ("seconds","motion","sends","paths"))
            or before["recovery_motion"]!=after["recovery_motion"]):
        raise ValueError("Different schedule or loss of recovery coverage")
    return dict(op=book.schema.op,count=k,prefix=" ".join(map(str,prefix)),action=program.mode,
              old=before["paths"],new=after["paths"],old_s=before["seconds"],new_s=after["seconds"],
              recovered=not before["ok"] and after["ok"],old_accept=before["ok"],new_accept=after["ok"],
              old_motion=before["motion"],new_motion=after["motion"],calls=after["sends"],
              stops=after["interruptions"],recovery=after["recovery_motion"])


def sample():
    for n in (81,87):
        for length in range(4):
            for values in product(range(4),repeat=length):
                yield inspect(n,values,Prefix("W"))
                if length<3:
                    yield inspect(n,values,Prefix("G",(SITES[length+1],)))


def table(data):
    for op,k,a in product(("all_max","all_min"),range(4),("W","G")):
        cases=[r for r in data if (r["op"],r["count"],r["action"])==(op,k,a)]
        if not cases:
            continue
        avg=lambda key:mean(v[key] for v in cases)
        yield dict(op=op,visible=k,action=a,checks=len(cases),
             before_paths=avg("old"),after_paths=avg("new"),before_bound=avg("old_s"),after_bound=avg("new_s"),
             old_admitted=sum(v["old_accept"] for v in cases),new_admitted=sum(v["new_accept"] for v in cases),
             recovered=sum(v["recovered"] for v in cases),recovery=avg("recovery"))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    args=p.parse_args()
    evidence=list(sample())
    save(args.prefix,"CHECKS",evidence)
    save(args.prefix,"VISIBLE",table(evidence))
    print(len(evidence),"verified windows, recovered",sum(r["recovered"] for r in evidence))
    for row in evidence:
        if row["prefix"]=="0 2":
            print(row)
