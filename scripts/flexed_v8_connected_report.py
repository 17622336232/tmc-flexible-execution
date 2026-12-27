"""Paired development results, keeping failed or unsupported mass visible."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path

from scripts.flexed_v8_connected_flights import (TASKS,PHASES,ARMS,jobs,identity,lines,
                            setup,digest,current)
from scripts.flexed_v8_connected import save

ARCHIVE="59f3bee2c148cc55495b2be1bd50bd6e9a154f4a8d3fa3571a486c57bf0d01f0"


def inspect(rows):
    if [identity(r) for r in rows]!=list(jobs()):
        raise ValueError("Missing, exchanged or additional observations")
    _,tapes=setup()
    for r in rows:
        if r["actual_requests"]:
            raise ValueError("Not simulation")
        if not r["complete"]:
            continue
        tape=tapes.get(r["series"])
        if (r["legs"][-1]!="H" or not r["reviewed"] or len(r["issued"])+1!=r["calls"] or
            [v["group"] for v in r["issued"]]!=r["observed"]):
            raise ValueError("Unchecked terminal")
        if r["arm"]=="connected" and r["telemetry"].get("opening")!=current(r["task"]):
            raise ValueError("No matching first measurement")
        if r["arm"]=="old" and r["telemetry"].get("opening"):
            raise ValueError("Prior arm used a treatment prediction")
        prefix=[]
        for m in r["issued"]:
            keys=m["group"]
            end=prefix+keys
            available=(end==["S1","S2","S3","S4"][:len(end)]
                and (len(keys)==1 or not prefix and len(keys)==4))
            if bool(tape and available)!=m["reused"]:
                raise ValueError("Carried a duration past an unmatched context")
            if m["reused"]:
                a,b=tape["pairs"][r["pair"]][1][tuple(keys)]
                if abs(a-m["total"])>1.e-5 or abs(b-m["submitted"])>1.e-5:
                    raise ValueError("Different camera timing")
            prefix=end


def group(rows):
    out=defaultdict(list)
    for row in rows:
        k=row["task"]
        if row["series"]:
            labels=(("measured",0,"all"),("measured",k,"all"),("measured",0,str(row["series"])))
        else:
            labels=(("design",0,"all"),("design",k,"all"),("uniform",0,"all"),
                    ("design",0,row["phase"]),("design",k,row["phase"]))
        for label in labels:
            out[label].append(row)
    return out


def rtime(row):
    return row["elapsed"] if row["complete"] else 720.


def scores(rows):
    for (scenario,n,t),subset in group(rows).items():
        target=defaultdict(dict)
        for r in subset:
            target[identity(r)[:-1]][r["arm"]]=r
        if any(set(v)!=set(ARMS) for v in target.values()):
            raise ValueError("Unmatched arm")
        count=len(set(k[0] for k in target))
        sums=Counter()
        def weight(key):
            return 1. if scenario=="uniform" else key[-1]
        for k in target:
            sums[k[0]]+=weight(k)
        if scenario=="measured" and t=="all" and any(abs(v-.8)>1.e-6 for v in sums.values()):
            raise ValueError("Lost unsupported layout")
        def avg(fn,arm):
            return sum(weight(k)*fn(z[arm],z["connected"])/sums[k[0]] for k,z in target.items())/count
        for a in ARMS:
            def field(name):
                return avg(lambda r,x:r[name],a) if all(name in i[a] for i in target.values()) else None
            gain=avg(lambda r,x:rtime(r)-rtime(x),a)
            complete=sum(p[a]["complete"] for p in target.values())
            evidence=[z[a] for z in target.values() if z[a]["complete"]]
            yield dict(panel=scenario,task=n,clock=t,arm=a,rows=len(target),done=complete,
                elapsed=avg(lambda r,x:rtime(r),a),saved=gain,
                all_five_saved=gain*.8 if scenario=="measured" and t=="all" else None,
                faster=avg(lambda r,x:int(rtime(r)>rtime(x)),a),
                shorter_call=field("best_first_s"),wait=field("wait"),calls=field("calls"),
                travel=field("travel"),shots=field("shots"),cpu_ms=field("cpu_ms"),
                peak_ms=max([q.get("peak_ms",0) for q in evidence]+[0]) or None,
                limited=sum(q.get("clipped",0) for q in evidence),
                P=field("P"),adopted=field("used"),G=field("G"),
                actual_P=sum(q.get("P",0) for q in evidence),
                actual_adopted=sum(q.get("used",0) for q in evidence),
                prefix_usable=sum(sum(len(i["group"]) for i in q["issued"] if i["reused"])==4
                                  for q in evidence) if scenario=="measured" else None)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("prefix",type=Path)
    opt=p.parse_args()
    data=lines(opt.path)
    inspect(data)
    table=list(scores(data))
    print("archived input",digest(opt.path)==ARCHIVE)
    save(opt.prefix,"SUMMARY",table)
    for r in table:
        if r["clock"]=="all" and r["task"]==0:
            print(r["panel"],r["arm"],r["rows"],*[round(r[k],4) if r[k] is not None else "-"
               for k in ("elapsed","saved","all_five_saved","faster","shorter_call")])
