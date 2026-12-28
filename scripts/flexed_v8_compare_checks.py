"""Independent, non-vacuous verification of the paired workbench journals."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
from scripts import flexed_v8_chronology as study
from scripts.flexed_v8_chronology import save,first


def issued(r):
    if (r["actual_requests"] or not r["complete"] or not r["reviewed"] or
            r["legs"][-1]!="H" or r["calls"]!=1+len(r["observed"]) or
            r["calls"]>14 or r["elapsed"]>720 or r["travel"]>240):
        raise ValueError("Missing delivery or terminal evidence")
    pending=[]
    events=r["decisions_live"]
    if r.get("transferred",True):
        if not (0<=r["timely"]<=r["used"]<=r["P"]) or r["width"]!=len(r["observed"][0]):
            raise ValueError("Inconsistent stored material or grouping")
        if r.get("variant")=="bound" and (r["G"] or r["P"]):
            raise ValueError("Off control had an advance")
    for v in events:
        i=v["step"]-2
        if (not 0<=i<len(r["observed"]) or v["group"]!=r["observed"][i]
            or set(v["seen"])!={k for g in r["observed"][:i] for k in g} or
            v["selected"]!="W" and not v["proven"]):
            raise ValueError("Uncertified action or future evidence")
        if i==0:
            pending.append((v["stage"],v["selected"],v["at"]))
    return json.dumps([r["observed"][0],pending],sort_keys=True)


def check(rows,expect,*,phase_key="cut"):
    groups=defaultdict(list)
    seen=set()
    for r in rows:
        key=r[phase_key],r["task"],r["variant"],r["phase"]
        cell=key+(r["mask"],r["fixture"])
        if cell in seen:
            raise ValueError("Repeated condition")
        seen.add(cell)
        groups[key].append((issued(r),r.get("clipped",0)))
    if not groups or len(groups)!=expect:
        raise ValueError("Missing control group")
    output=[]
    for key,samples in sorted(groups.items()):
        good={s for s,k in samples if not k}
        if len(good)!=1:
            raise ValueError("First decision depended on a future condition")
        output.append(dict(cutoff=key[0],task=key[1],variant=key[2],clock=key[3],rows=len(samples),
                   distinct=len(set(s for s,c in samples)),supported=len(good),
                   limited=sum(k>0 for _,k in samples)))
    return output


def accounting(path):
    # Whole-task identity. Only the established event calendar defines
    # movement and net blocking. Non-flight work remains visible.
    records=[]
    with path.open() as f:
        from csv import DictReader
        panel=list(DictReader(f))
    indexed={}
    for r in panel:
        key=(r["variant"],int(r["cut"]),int(r["task"]),r["clock"])
        indexed.setdefault(key,{})[r["arm"]]=r
    for key,items in indexed.items():
        selector,cut,task,clock=key
        a=items["flexed"]
        if any(int(v["rows"])!=int(v["delivered"]) for v in items.values()):
            raise ValueError("Do not decompose capped failures as time spent")
        for mode in ("srdrone","typefly"):
            b=items[mode]
            def diff(name):
                return float(a[name])-float(b[name])
            records.append(dict(cut=cut,policy=selector,task=task,clock=clock,peer=mode,
                 time_gap=diff("total_s"),blocked_gap=diff("wait"),flight_gap=diff("travel"),
                 other_gap=diff("total_s")-diff("wait")-diff("travel"),
                 call_gap=diff("calls"),shot_gap=diff("shots")))
    return records


def inspect(prefix):
    result=[]
    for stem,groups in (("chronology01",90),("same01",90),("ind01",15)):
        path=first.HOME/(stem+".jsonl")
        meta,=first.lines(Path(str(path)+".times"))
        if first.digest(path)!=meta.get("hash",meta.get("sha")):
            raise ValueError("Changed trace")
        v=first.lines(path)
        checks=check(v,groups,phase_key="cutoff" if stem=="chronology01" else "cut")
        print(stem,len(checks),sum(x["rows"] for x in checks),sum(x["limited"] for x in checks))
        result.extend(dict(r,study=stem) for r in checks)
    save(prefix,"PREFIXES",result)
    save(prefix,"TIME_GAPS",accounting(Path("docs/FLEXED_V8_CHRONOLOGY_OVERVIEW.csv")))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("export",type=Path)
    inspect(p.parse_args().export)
