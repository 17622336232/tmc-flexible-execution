"""Causal controls for custody, release and carrying two observations."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import json
from statistics import mean
from scripts.flexed_v8_custody_control import ARMS,CASES,execute,visible,digest,lines,live
from scripts.flexed_v8_retained_record import history,save,SELECTED,EXTRA


def order():
    for i,(n,t,s) in enumerate(product(CASES,live.PHASES,(0,1))):
        for j in range(len(ARMS)):
            yield n,s,t,ARMS[(i+j)%len(ARMS)]


def key(v):
    return tuple(v[k] for k in ("task","sign","phase","arm"))


def verify(r):
    if not r["complete"]:
        return
    if (not r["reviewed"] or r["motions"][-1]!="H" or r["elapsed"]>720 or r["calls"]>14 or
            r["actual_requests"] or len(r["goals"])!=len(set(r["goals"])) or
            bool("D4" in r["goals"])!=bool(r["sign"]) or
            "D4" in r["goals"] and r["goals"].index("D4")<r["goals"].index("S4")):
        raise ValueError("Unexpected branch evidence")
    wanted={"S"+str(i+1) for i in range(4)}
    wanted|={"D"+str(i+1) for i,v in enumerate(visible(r["task"])+str(r["sign"])) if v=="1"}
    if set(r["goals"])!=wanted or r["exposures"]!=len(wanted):
        raise ValueError("Coverage or grant mismatch")
    if r["phase"]=="no-window" and (r["attempts"] or r["moves"]):
        raise ValueError("No open delay")
    if r["kept"] and (r["arm"]!="retain" or r["kept"]!=1 or len(r["sources"])!=1 or
            r["sources"][0]["intervening"]!=1 or r["sources"][0]["site"]!="D4"):
        raise ValueError("Unconfirmed delayed use")


def run(path,resume):
    requested=list(order())
    old=lines(path) if resume else []
    if [key(v) for v in old]!=requested[:len(old)]:
        raise ValueError("Unexpected prefix")
    if len(old)<len(requested):
        with path.open("a" if resume else "x") as f:
            for n,v,t,a in requested[len(old):]:
                try:
                    r=execute(n,v,t,a)
                    verify(r)
                except (RuntimeError,KeyError,AssertionError,ValueError,TimeoutError) as exc:
                    r=dict(task=n,sign=v,phase=t,arm=a,actual_requests=0,complete=False,
                           error=type(exc).__name__,reason=str(exc)[:150])
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    rows=lines(path)
    print(digest(path),len(rows),Counter((v["arm"],v["complete"]) for v in rows))
    print("kept",sum(r.get("kept",0) for r in rows),"clipped",sum(r.get("clipped",0) for r in rows))


def checked(rows):
    if [key(v) for v in rows]!=list(order()):
        raise ValueError("Missing positions")
    values={}
    for r in rows:
        verify(r)
        values[key(r)]=r
    return values


def cost(r):
    return r["elapsed"] if r["complete"] else 720.


def compare(values):
    for n,s,t in product(CASES,(0,1),live.PHASES):
        q={a:values[n,s,t,a] for a in ARMS}
        lower=min(cost(x) for x in q.values())
        a,b=q["advance"],q["retain"]
        completed=all(v["complete"] for v in q.values())
        def difference(k):
            return a[k]-b[k] if a["complete"] and b["complete"] else None
        pair=a["complete"] and b["complete"]
        yield dict(task=n,clock=t,release=s,complete=completed,
             **{"cost_"+k:cost(v) for k,v in q.items()},oracle=lower,
             kept=b.get("kept"),same_questions=pair and a["goals"]==b["goals"],
             same_start=pair and a["moves"]==b["moves"],flight=difference("travel"),
             wait=difference("wait"),photos=difference("shots"),motion_saving=cost(a)-cost(b),
             share_better=cost(q["local"])-cost(b),known_better=cost(q["known-first"])-cost(b),
             carry_ms=b.get("handoff_ms"),earlier_moves=" ".join(b.get("moves",())),
             clipped=sum(x.get("clipped",0) for x in q.values()),
             sparse=sum(bool(x.get("thin") or x.get("missing")) for x in q.values()))


def circumstances(values):
    for n,t,a in product(CASES,live.PHASES,ARMS):
        x,y=(values[n,v,t,a] for v in (0,1))
        def footprint(q):
            return [(r["at"],r["available"],r["conditions"]) for r in q["attempts"]]
        issued=x["complete"] and y["complete"]
        yield dict(task=n,clock=t,arm=a,matched=issued and footprint(x)==footprint(y),
                   same_departure=issued and x["moves"]==y["moves"],
                   count=len(x["moves"]) if issued else None,
                   choices=" ".join(x["choices"]) if issued else "",
                   moved=" ".join(x["moves"]) if issued else "",
                   status=" ".join(x["reasons"]) if issued else "",
                   ok=issued,clipped=x.get("clipped",0)+y.get("clipped",0))


def table(values):
    for n in ("six",*CASES):
        for t,a in product(("all",*live.PHASES),ARMS):
            rows=[v for (k,_,c,b),v in values.items() if (k in SELECTED if n=="six" else k==n)
                   and (t=="all" or t==c) and a==b]
            ok=[v for v in rows if v["complete"]]
            def average(key):
                return mean(v[key] for v in ok) if ok else None
            yield dict(block=n,clock=t,arm=a,cells=len(rows),passed=len(ok),capped=mean(map(cost,rows)),
                       wait=average("wait"),flight=average("travel"),shots=average("shots"),
                       calls=average("calls"),ms=average("cpu_ms"),clipped=sum(q["clipped"] for q in ok),
                       applied=sum(q["kept"] for q in ok),
                       remote=sum(len(q["sources"]) for q in ok),
                       multiple=sum(len(q["moves"])>1 for q in ok),
                       incomplete_cost=sum(bool(q["thin"] or q["missing"]) for q in ok))


def result(path,prefix):
    values=checked(lines(path))
    same=list(circumstances(values))
    matrix=list(compare(values))
    costs=list(table(values))
    for k,tab in (("CHECKS",same),("PAIRS",matrix),("TOTAL",costs)):
        save(prefix,k,tab)
    for r in costs:
        if r["block"]=="six" and r["clock"]=="all":
            print(r["arm"],r["passed"],*(round(r[k],4) for k in
                       ("capped","wait","flight","shots","calls","applied","remote","multiple")))
    print("incompatible",sum(not q["same_departure"] for q in same),
          "thin",sum(q["sparse"] for q in matrix))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--report",type=Path)
    opt=p.parse_args()
    if opt.report:
        result(opt.path,opt.report)
    else:
        run(opt.path,opt.resume)
