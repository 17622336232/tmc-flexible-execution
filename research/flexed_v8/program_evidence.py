"""Evidence for previously executed observation programs.

Only a chronological sequence of accepted readings can license the next
historical prompt. A matching sequence is not an independent quality test.
"""
from dataclasses import dataclass
from math import isfinite,fsum

from .attachments import shown_ids
from .repaired_reference import canonical


class Incomparable(ValueError):
    """Retain the episode, without giving it cost credit for missing work."""


def check(condition,reason):
    if not condition:
        raise Incomparable(reason)


def release(schema,sites,facts):
    """Use only a preceding accepted reading, never a hidden designation."""
    if getattr(schema,"pair_sources",False):
        return {k for k in sites if k in facts and facts[k].get("possible") is True}
    return schema.released(sites,facts)


def accepted(entries):
    data={}
    for r in entries:
        key=r.get("object_id")
        check(type(key) is str and key not in data,"repeated-claim")
        data[key]=r
    return data


@dataclass(frozen=True)
class Slot:
    views: tuple
    start: float
    sent: float
    end: float
    granted: float
    pre: float

    @property
    def width(self):
        return len(self.views)

    @property
    def cost(self):
        return self.end-self.start

    @property
    def available(self):
        return self.end-self.sent


def verify(jobs,acks,spec,task,signature,sites,photo,*,repeated=False):
    check(len(jobs)>1,"no-instrument-call")
    items={}
    facts={}
    slots=[]
    prior=jobs[0]["return_monotonic_seconds"]
    for step,job in enumerate(jobs[1:],2):
        data=job["input"]
        q=data.get("question_photos",())
        check(q and job.get("instructions_sha256")==signature and
                set(data.get("geometry",{}))=={"station","position","yaw"} and
                not data.get("last_tool_feedback"),"different-instrument-or-replan")
        check(job["model"]=="gpt-6.1-terra" and job["reasoning_effort"]=="medium" and
              data["authorized_task"]==task,"unmatched-setup")
        start=job["dispatched_monotonic_seconds"]
        end=job["return_monotonic_seconds"]
        written=job.get("connection_phase_seconds",{}).get("submitted")
        check(start>=prior and end>start,"overlap")
        check(not job.get("error") and type(written) in (float,int) and
              0<=written<end-start and isfinite(end-start),"no-confirmed-read")
        check(canonical(data.get("records") or [])==canonical(list(items.values())),
              "unmatched-accepted-context")
        keys=tuple(x["view"] for x in q)
        ids=[x["image_id"] for x in q]
        check(shown_ids(data)==ids and len(set(keys))==len(q)==len(set(ids))==len(job["image_sha256"]),
              "unaligned-attachment")
        check(data.get("current_image_id")==ids[-1] and data["geometry"]["station"]==keys[-1],
              "nonlocal-current-view")
        repeat=repeated and step==3 and keys==sites
        permitted=release(spec,sites,facts)
        for key,row,token,sha in zip(keys,q,ids,job["image_sha256"]):
            check(row["object_id"]==key and row["field"]==spec.name(key) and
                  (key not in items or repeat and items[key]["evidence_image_id"]==token),
                  "changed-question")
            check(key in sites or key.startswith("D") and "S"+key[1:] in permitted,"not-released")
            check(photo(key,token,sha,start),"unbound-image")
        answer=(job.get("output") or {}).get("records",[])
        ack=acks.get(step,{})
        check(ack.get("accepted")==list(keys) and not ack.get("violations") and not ack.get("conflict")
               and set(ids)<=set(ack.get("source_ids",[])) and end<=ack.get("t",-1)
               and len(answer)==len(q),"missing-acceptance")
        for key,token,r in zip(keys,ids,answer):
            params=spec.fields(r,sites)
            check(r.get("object_id")==key and r.get("evidence_image_id")==token and len(params)==1
                  and params[0][0]==key,"different-source-or-reading")
            if repeat:
                check(canonical(items.get(key))==canonical(r),"reread-conflict")
            items[key]=r
            facts[key]=params[0][1]
        prior=ack["t"]
        prep=job.get("preparation_seconds")
        check(isinstance(prep,dict) and prep and all(isfinite(z) and z>=0
              for z in prep.values()),"unknown-preparation")
        slots.append(Slot(keys,start,start+written,end,prior,fsum(prep.values())))
    return slots,items,facts


def terminal(spec,sites,items,values,report):
    check(report.get("outcome")=="accepted" and
          canonical(accepted(report.get("records",[])))==canonical(items),"report-mismatch")
    released=release(spec,sites,values)
    needed={"D"+k[1:] for k in released}
    if getattr(spec,"single_target",False):
        check(len(released)==1 and all(values[k]["asset_id"]==spec.target for k in released),
              "target-unconfirmed")
        needed|=set(items)&set(sites)
    else:
        needed.update(sites)
    check(needed==set(items),"wrong-coverage")
    return "".join("1" if k in released else "0" for k in sites)


def timing(slots,actions):
    """Same delivered job, two realizable *clock schedules* and a relaxation.

    actions only contain completed moves and camera operations, carrying
    their archived start and finish. Original programs do not overlap
    these actions with instrument calls. The more optimistic bounds
    cannot be read as the actually observed running time.
    """
    check(all(0<=a<b and isfinite(b-a) for a,b in actions) and all(
            x[1]<=y[0] for x,y in zip(actions,actions[1:])),"invalid-motion-calendar")
    clock=fsum(b-a for a,b in actions)
    wait=fsum(v.cost+v.pre for v in slots)
    check(not any(a<v.end and b>v.start for v in slots for a,b in actions),"overlap-already-used")
    allowed=0.
    for x,y in zip(slots,slots[1:]):
        # Only after an already released detail. The next stop is then
        # known before receiving the current complete detail. The home leg
        # must wait for final acceptance and receives no concurrency bonus.
        if x.width!=1 or not x.views[0].startswith("D"):
            continue
        following=fsum(b-a for a,b in actions if a>=x.granted and b<=y.start)
        allowed+=min(x.available,following)
    best=fsum(v.available for v in slots[:-1])
    return dict(physical=clock,instrument=wait,serial=clock+wait,known_overlap=allowed,
           known=clock+wait-allowed,max_overlap=best,lower=clock+wait-best,
           prep=fsum(v.pre for v in slots))
