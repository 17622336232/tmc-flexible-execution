"""Paired task-budget checks. No real flight, image inference or outcome estimate."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write


def checked(d):
    expected={("".join(bits),lost) for bits in product("01",repeat=6)
              for lost in range(1 if "1" not in bits else 4)}
    rows={}
    for e in d["events"]:
        k=(e["mask"],e["loss"])
        if (k in rows or k not in expected or type(e["delivered"]) is not bool
            or k[0].count("1")!=e["conditions"] or e["sent"]+e["calls_left"]!=14
            or not 1<=e["sent"]<=14 or e["algorithm"]!=d["arm"]
            or e["delayed"]!=bool(d["delay"]) or not 0<=e["omitted"]<=k[1]):
            raise ValueError("Incomplete, duplicate or unmatched trace")
        if e["delivered"] and (k[1]!=e["omitted"] or e["route"][-1]!="H"):
            raise ValueError("Premature delivery")
        if not d["detail_control"] and e["detail_pairs"]:
            raise ValueError("Unregistered pairing")
        for pair in e["detail_pairs"]:
            if (len(set(pair))!=2 or len(pair)!=2 or
                    any(name not in {"D%d"%(i+1) for i,bit in enumerate(k[0]) if bit=="1"}
                        for name in pair)):
                raise ValueError("Unreleased detail")
        rows[k]=e
    if set(rows)!=expected:
        raise ValueError("Missing case")
    return rows


def compare(off,on):
    for v in ("implementation","source","config","arm","prior","delay"):
        if off[v]!=on[v]:
            raise ValueError("Different "+v)
    if off["detail_control"] is not False or on["detail_control"] is not True:
        raise ValueError("Expected control and treatment")
    a,b=checked(off),checked(on)
    def sample(keys):
        yes=[k for k in keys if b[k]["delivered"]]
        both=[k for k in yes if a[k]["delivered"]]
        return dict(rows=len(keys),before=sum(a[k]["delivered"] for k in keys),after=len(yes),
                restored=len(yes)-len(both),lost=sum(a[k]["delivered"] and not b[k]["delivered"] for k in keys),
                changed_route=sum(a[k]["route"]!=b[k]["route"] for k in keys),
                changed_frontal=sum(a[k]["pairs"]!=b[k]["pairs"] for k in keys),
                paired_reads=sum(len(b[k]["detail_pairs"]) for k in keys),
                paired_delivery=len(both),
                same_success_sends_skipped=sum(a[k]["sent"]-b[k]["sent"] for k in both),
                sends=[sum(z[k]["sent"] for k in keys) for z in (a,b)],
                compute_limits=[sum(z[k]["overruns"] for k in keys) for z in (a,b)])
    failure_signals=Counter()
    missing=Counter()
    for k,v in b.items():
        if v["delivered"]:
            continue
        reasons=tuple(dict.fromkeys(name for _,name in v["detail_policy"]))
        failure_signals[",".join(reasons) or "none"]+=1
        missing[str(v["loss"]-v["omitted"])]+=1
    return dict(algorithm=off["arm"],delay=off["delay"],all=sample(list(a)),
                by_releases={str(n):sample([k for k in a if a[k]["conditions"]==n]) for n in range(7)},
                by_omissions={str(n):sample([k for k in a if k[1]==n]) for n in range(4)},
                observed_failure_signals=failure_signals,omissions_unreached_on_failures=missing,
                scope="Synthetic. Cases exhaust six front masks and 0..3 last-ID omissions. Times are artificial. "
                      "Reasons are co-occurrences, not inferred causes. Saved sends restricted to joint successes.")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("off",type=Path)
    parser.add_argument("on",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    result=compare(read(args.off),read(args.on))
    write(args.out,dict(source=digest(Path(__file__)),inputs=list(map(digest,(args.off,args.on))),**result))
    for k in ("all","observed_failure_signals","omissions_unreached_on_failures"):
        print(k,json.dumps(result[k]))
    print("releases",[(k,r["before"],r["after"],r["rows"]) for k,r in result["by_releases"].items()])
