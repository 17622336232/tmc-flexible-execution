"""Blind camera archive. No evaluator import, environmental status or label."""
from collections import defaultdict
from pathlib import Path
from research.flexed_v8.scalar_history import compile_bank,observe
from research.flexed_v8.release_context import gate
from research.flexed_v8.split_survey import cases
from research.flexed_v8.scalar_read import shape
from scripts.flexed_v8_split_trial import (
    ROOT,ORDER,PREVIOUS,SENSORS,source,lines,digest,NAMES,read,write,digest_json)
from scripts.flexed_v8_split_resume import position,verify,timeout

REGISTRATION="b6b20109f4fd0ebcb3e4a0d5b12dd46dfad9e51baf254bda48aaeaf5d111d277"
FROZEN=ROOT/"observed.json"


def get():
    if digest(ROOT/"registration.json")!=REGISTRATION:
        raise ValueError("Registered jobs changed")
    q,receipts,n=verify()
    if (n!=PREVIOUS+SENSORS or len(receipts)!=SENSORS
            or not all(v["attempts"]==1 and (v["returned"] or timeout(i)) for i,v in enumerate(receipts))):
        raise ValueError("Calibration is not closed")
    data=defaultdict(list)
    sensors={n:source(n)[1] for n in ORDER}
    seals=[]
    for i,job in enumerate(q["jobs"]):
        ep=position(i)
        call,=lines(ep/"model_calls.jsonl")
        seals.append(digest(ep/"sealed.json"))
        name=job["block"]
        event=observe(job,call,sensors[name])
        if event["shape"]!=job["instrument"]:
            raise ValueError("Different camera")
        data[name].append((job["part"],event))
    if tuple(data)!=ORDER:
        raise ValueError("Wrong enrollment order")
    return sensors,data,digest_json(seals)


def triple(sensor,observations):
    by={tag:[e for k,e in observations if k==tag] for tag in "ABC"}
    first=by["A"]
    grouped,=by["C"]
    front,=by["B"]
    full=grouped["sources"]
    if (len(observations)!=6 or len(first)!=4 or len(full)!=4
            or tuple(row[0] for row in full)!=NAMES
            or front["sources"]!=full[:3] or any(j["sources"]!=[s] for j,s in zip(first,full))
            or len({p[1] for p in full})!=4 or len({p[2] for p in full})!=4
            or any(e["block"]!=front["block"] or e["side"]!="S" or e["shape"]!=front["shape"]
                   or e["field"]!=sensor.first for _,e in observations)
            or shape(sensor,sensor.first)!=front["shape"]):
        raise ValueError("Each service must address the same ordered, authorized pictures")
    def bundle(parts):
        return dict(duration=[j["duration"] for j in parts],write_s=[j["write_s"] for j in parts],
                    values=[v for j in parts for v in j["answers"]],
                    status=next((j["status"] for j in parts if j["status"]!="complete"),"complete"))
    a,b,c=bundle(first),bundle((front,first[-1])),bundle([grouped])
    return dict(block=front["block"],field=sensor.first,release=gate(sensor),
                order=list(NAMES),instrument=front["shape"],cut=3,bound=True,shared_last=True,
                agree=(a["values"]==b["values"]==c["values"] and len(a["values"])==4
                       and all(v["status"]=="complete" for v in (a,b,c))),
                each=a,joint=c,split=b)


def prepare(sensors,data):
    combined=[]
    segments=[]
    for n,entries in data.items():
        segments.append(triple(sensors[n],entries))
        combined.extend(e for part,e in entries if part!="B")
    bank=compile_bank(combined)
    for s in segments:
        v,=[x for x in bank["series"] if x["block"]==s["block"]]
        if any(v[name][0][k]!=s[alt][k] for name,alt in (("each","each"),("together","joint"))
               for k in ("duration","write_s","values","status")):
            raise ValueError("Split comparison changed a normal service")
    return dict(scalar_bank=bank,split_history=segments)


def install(history,data,sensor):
    """The original reader is preserved outside the validated primary field."""
    sig=shape(sensor,sensor.first)
    rows,reason=cases(data["split_history"],sensor,NAMES,3,45.,scalar=True)
    if len(rows)!=4 or reason:
        raise ValueError("No matching first-three calibration")
    old=[tuple(v) for v in history.get("observed_shapes",[]) if v[0]!=sensor.first]
    sizes={(sensor.first,k) for k in (1,4)}
    # The three-photo history is for a prefix only. It cannot price a
    # later subset of different views or a follow-up measurement.
    bank={k:[row for row in items if row["shape"]==sig] for k,items in data["scalar_bank"].items()}
    if (len(bank["services"])!=20 or {s["block"] for s in bank["series"]}!={x["block"] for x in rows}
            or any(x["n"] not in (1,4) for x in bank["services"])):
        raise ValueError("Wrong service profile")
    return dict(history,scalar_bank=bank,split_history=rows,observed_shapes=sorted(set(old)|sizes))


def export():
    sensors,d,c=get()
    return dict(record=REGISTRATION,receipts=c,**prepare(sensors,d))


def checked():
    data=export()
    if read(FROZEN)!=data:
        raise ValueError("History changed")
    return data


if __name__=="__main__":
    if not FROZEN.exists():
        write(FROZEN,export())
    bank=checked()
    print("receipt hash",bank["receipts"],"history",digest(FROZEN))
    print("images measured",len(bank["split_history"])*4,"normal services",len(bank["scalar_bank"]["services"]))
