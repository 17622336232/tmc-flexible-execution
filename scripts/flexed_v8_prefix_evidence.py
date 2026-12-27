"""Seal the comparable part of interrupted first reads, with no hidden scores.

The runtime gets counts and an identity of an already signed history row.
Nothing here sends prompts, creates answers or mutates an observation.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.mission_policy import load_data
from scripts.flexed_v8_mission_protocol import PACK,PACK_HASH
from scripts.flexed_v8_stream_sources import (FULL,inputs,signatures,ARM,typed,
                    root,layout_checks,lines,read,sequences,assemble,ORDER)
from scripts.flexed_v8_stage_bank import digest,input_scope

RULES=Path("docs/FLEXED_V8_PREFIX_PROGRAMS.md")
LOCK="164e94aa20a8d944cb04a13b1b5e52743d718fbc0b50de3b387c5225ba731d7a"


@dataclass(frozen=True)
class Cut:
    count: int
    full: bool
    issue: str


def key(field,block,sample):
    return sha256(json.dumps([field,block,sample],sort_keys=True,allow_nan=False,
                              separators=(",",":")).encode()).hexdigest()


def incomplete(bank):
    """Join only to the instrument actually issued, not to its final grade."""
    sig=signatures()
    for row in bank:
        for x in row["each"]:
            if not typed(x) or x["status"]=="complete":
                continue
            n=FULL[int(row["block"].split("-")[-1])]
            d=root(n)
            layout_checks(d,read(d/"registration.json")["config"])
            found=[]
            for arm in ARM:
                raw=sequences(d,arm,sig)
                s=assemble([raw],row["block"])
                if not s or s["each"]!=[x]:
                    continue
                c=inputs(d,arm,raw,x,sig)
                found.append((arm,c))
            if len(found)!=1:
                raise ValueError("First-reading clock not uniquely attributable")
            arm,c=found[0]
            yield n,arm,row["field"],row["block"],x,c


def book():
    if digest(PACK)!=PACK_HASH or digest(RULES)!=LOCK:
        raise ValueError("Changed cutoff, history or study")
    series=load_data(read(PACK))["base"]["first_streams"]["series"]
    out={}
    for n,arm,field,block,x,c in incomplete(series):
        k=key(field,block,x)
        if k in out or n>87 or not 0<=c.valid<=len(x["duration"]):
            raise ValueError("Corrupted cut")
        out[k]=Cut(c.valid,c.exact,c.reason)
    return out


def sequence(x):
    """A shutter alone is not a signature. A missing question ends the trace."""
    rows=[]
    for j in x[1:]:
        qs=j["input"].get("question_photos",())
        if not qs or input_scope(j["input"])!="instrument":
            break
        if shown_ids(j["input"])!=[v["image_id"] for v in qs]:
            raise ValueError("Unexpected attachment")
        rows.append(tuple(v["view"] for v in qs))
        if j.get("error"):
            break
    return tuple(rows)


def until(first,second):
    for i,(a,b) in enumerate(zip(first,second)):
        if a!=b:
            return i
    return min(len(first),len(second))


def prefixes():
    # Diagnostic only. No entries from this table go to the policy.
    for n in (58,63,75,82,85):
        d=root(n)
        layout_checks(d,read(d/"registration.json")["config"])
        for arm in ARM:
            if arm=="original":
                continue
            src=d/arm/"private/robot"
            jobs=lines(src/"model_calls.jsonl")
            events=lines(src/"scheduler.jsonl")
            issued=sequence(jobs)
            flow=tuple((k,) for k in ORDER)
            interrupts=[(i+1,j.get("error",{}).get("code")) for i,j in enumerate(jobs) if j.get("error")]
            keys=tuple(s for group in issued for s in group if s.startswith("D"))
            proposed=tuple(g for s in ORDER for g in (((s,),("D"+s[1:],))
                           if "D"+s[1:] in keys else ((s,),)))
            accepted={e["call"]:tuple(e.get("accepted",())) for e in events if e["event"]=="receipt"}
            leading=0
            for j,expected in enumerate(issued,2):
                if accepted.get(j)!=expected:
                    break
                leading+=1
            k=until(issued,flow)
            t=sum(j["return_monotonic_seconds"]-j["dispatched_monotonic_seconds"]
                  for j in jobs[1:k+1])
            yield dict(layout=n,arm=arm,
                 issued=" ".join("+".join(g) for g in issued),accepted_before_gap=leading,
                 survey_signature=k,observed_until_divergence_s=t,
                 immediate_order=bool(keys) and issued==proposed,
                 through_survey=issued[:4]==flow,full_batch=issued[:1]==(ORDER,),
                 failures=len(interrupts),first_error_call=interrupts[0][0] if interrupts else 0,
                 error_in_survey_order=bool(interrupts and 2<=interrupts[0][0]<=k+1))


if __name__=="__main__":
    from argparse import ArgumentParser
    from scripts.flexed_v8_context_measure import save
    a=ArgumentParser()
    a.add_argument("prefix",type=Path)
    b=a.parse_args()
    print("clock cuts",len(book()))
    save(b.prefix,"DIVERGENCE",list(prefixes()))
