"""Logged time decomposition and fixed-service sensitivity, with no new inference.

Only publish role, cost and relative intervals. Treat an extra confirmation
as a different request shape with its own observed timing support.
"""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from csv import DictReader
from pathlib import Path
from statistics import mean,median
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_field_protocol import ARM,GROUPS,SOURCES,BASE,study,PRIVATE
from scripts.flexed_v8_flight_clocks import (intervals,local_check_samples,percentiles,
                                               check_cpu,validate)
from scripts.flexed_v8_field_report import public as field_public
from scripts.flexed_v8_joint_clocks import bank,compare,role
from scripts.flexed_v8_joint_report import METRICS,verify
from scripts.flexed_v8_material_report import choices,save_table


def clocks():
    from scripts.flexed_v8_sensor_trial import audit
    result,_=bank()
    jobs=read(PRIVATE/"registration.json")
    checks=audit(jobs)
    extra=defaultdict(lambda:defaultdict(list))
    for i,(q,t) in enumerate(zip(jobs["jobs"],checks)):
        c,=lines(PRIVATE/("q%02d"%i)/"model_calls.jsonl")
        if t["complete"]:
            extra[role(1,c)][q["block"]].append(c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"])
    for k,blocks in extra.items():
        if len(blocks)>=4:
            durations=sorted(median(rows) for rows in blocks.values())
            i=(len(blocks)-1)//4
            result[k]=(durations[i],median(durations),durations[-1-i])
    return result


def decisions(n):
    """Attribute every early shutter, even if it was subsequently discarded."""
    home=BASE/("row-cross%02d"%n)/"flexed"
    log=lines(home/"private/robot/scheduler.jsonl")
    jobs=lines(home/"private/robot/model_calls.jsonl")
    grade=read(home/"grade.json")
    for c in choices(n):
        k=c["destination"]
        j=c["step"]
        evidence=grade["evidence"].get(k)
        photo=[e for e in log if e["event"]=="advance-photo" and e["step"]==j and e["site"]==k]
        if len(photo)>1:
            raise ValueError("Ambiguous advance")
        captured=""
        proof=False
        if photo:
            captured=round(jobs[j-1]["return_monotonic_seconds"]-photo[0]["received"],6)
            proof=bool(grade["strict"] and evidence and evidence["call"]>j and
                       evidence["exposure"]==photo[0]["exposure"])
        yield dict(c,advance_shutter_s=captured,kept_shutter=proof,
                   timely_accepted=bool(proof and captured>0))


def tables(groups,flights):
    flight_rows=[event for n in groups for m in ARM for event in intervals(n,m)]
    validate(flight_rows,flights)
    cpu=[event for n in groups for event in local_check_samples(n)]
    check_cpu(cpu,flights)
    actions=[event for n in groups for event in decisions(n)]
    for n in groups:
        mine,=[r for r in flights if r["method"]=="flexed" and int(r["group"][-2:])==n]
        here=[v for v in actions if int(v["group"][-2:])==n]
        if (sum(v["dispatched"] for v in here)!=int(mine["early"]) or
                sum(v["timely_accepted"] and v["decision"].startswith("P") for v in here)
                !=int(mine["strict_early_material"])):
            raise ValueError("Divergent action attribution")
    return {"intervals":flight_rows,"decisions":actions,"cpu":cpu}


def partition(flights):
    book={(r["group"],r["method"]):r for r in flights}
    if len(book)!=len(flights):
        raise ValueError("Repeated attempt")
    for group in sorted({v[0] for v in book}):
        f=book[group,"flexed"]
        for m in ARM[:-1]:
            b=book[group,m]
            def gap(field):
                return float(b[field])-float(f[field])
            # The incurred wait at each step is a measured critical-path
            # accounting component. It is not a causal algorithm estimate.
            phases=("entry_s","reader_s","controller_s","flight_s","shutter_s","other_s")
            incurred=gap("elapsed_s")
            total=gap("restricted_s")
            if abs(sum(gap(k) for k in phases)-incurred)>.0001:
                raise ValueError("Time partition failed")
            yield dict(group=group,task=f["task"],reference=m,both_passed=b["passed"]==f["passed"]=="True",
                       **{k:round(gap(k),6) for k in phases},
                       waiting_s=round(gap("wait_s"),6),actual_s=round(incurred,6),
                       failure_adjustment_s=round(total-incurred,6),restricted_s=round(total,6),
                       calls=int(b["dispatched"])-int(f["dispatched"]))


def check_or_create(path,rows,create):
    if not rows:
        raise ValueError("No observations")
    if create:
        save_table(path,rows)
    with path.open() as src:
        if list(DictReader(src))!=[{k:str(v) for k,v in r.items()} for r in rows]:
            raise ValueError("Table mismatch "+str(path))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--end",type=int,choices=GROUPS,default=GROUPS[-1])
    p.add_argument("--file",type=Path,default=Path("docs/FLEXED_V8_FIELD_METRICS.csv"))
    p.add_argument("--stem",type=Path,default=Path("docs/FLEXED_V8_FIELD"))
    p.add_argument("--old",action="store_true")
    p.add_argument("--create",action="store_true")
    a=p.parse_args()
    selected=SOURCES if a.old else tuple(n for n in GROUPS if n<=a.end)
    flights=verify(METRICS,selected) if a.old else field_public(a.file,selected)
    if a.old and a.stem==Path("docs/FLEXED_V8_FIELD"):
        p.error("Use a distinct stem for old results")
    data=tables(selected,flights)
    data["partition"]=list(partition(flights))
    if not a.old:
        data["clocks"]=list(compare(selected,clocks(),contract=study))
    for key,items in data.items():
        check_or_create(Path(str(a.stem)+"_"+key.upper()+".csv"),items,a.create)
    print(len(flights),{k:len(v) for k,v in data.items()},percentiles(data["cpu"]))
    print("P G W",Counter(v["decision"][:1] for v in data["decisions"]))
    for ref in ARM[:-1]:
        rows=[v for v in data["partition"] if v["reference"]==ref and v["both_passed"]]
        if rows:
            print(ref,"both",len(rows),"wait gap, elapsed gap",
                  *(round(mean(v[k] for v in rows),3) for k in ("waiting_s","actual_s")))
