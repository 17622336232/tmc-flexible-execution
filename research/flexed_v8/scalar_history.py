"""Frozen paired readout histories built from previous services only.

No evaluation keys enter the policy. The complete paired measurement, not
each photo, is the sampling unit. Distinct camera descriptions with a
shared field name have distinct support.
"""
from collections import defaultdict
from hashlib import sha256
from .scalar_read import shape,validated
from .inspection import Inspection


def observe(job,call,schema):
    from scripts.flexed_v8_sensor_projection import packet
    questions=[item["question"] for item in job["items"]]
    prompt,data=packet(schema,questions)
    photos=[item["digest"] for item in job["items"]]
    field=questions[0]["field"]
    if (call["input"]!=data or data!=job["input"] or job["prompt"]!=prompt
            or call["instructions_sha256"]!=sha256(prompt.encode()).hexdigest()
            or call["image_sha256"]!=photos or call["model"]!="gpt-6.1-terra"
            or call["reasoning_effort"]!="medium" or job["width"]!=len(questions)
            or any(q["view"][0]!=job["section"] for q in questions)):
        raise ValueError("Altered sensor trial")
    t=call["return_monotonic_seconds"]-call["dispatched_monotonic_seconds"]
    u=call.get("connection_phase_seconds",{}).get("submitted")
    if not t>0 or u is not None and not 0<=u<=t:
        raise ValueError("Impossible service clock")
    result=validated(schema,questions,call.get("output"))
    status=("failed" if call.get("error") else "unresolved" if result is None or len(result)!=len(questions)
            else "complete")
    sites=[q["view"] for q in questions]
    return dict(shape=shape(schema,field),field=field,block="sensor-%d"%job["block"],scope="instrument",
                side=job["section"],sources=[(q["view"],q["image_id"],p) for q,p in zip(questions,photos)],
                status=status,duration=t,write_s=u,
                answers=[result[k] for k in sites] if status=="complete" else [])


def compile_bank(rows):
    """Pair by actual image identities and order, retaining disagreement."""
    sets=defaultdict(list)
    for r in rows:
        sets[r["shape"],r["block"],r["side"],r["field"]].append(r)
    series=[]
    detail=[]
    services=[]
    def stack(items):
        return dict(scope="instrument",duration=[j["duration"] for j in items],
                    write_s=[j["write_s"] for j in items],
                    status=next((j["status"] for j in items if j["status"]!="complete"),"complete"),
                    values=[v for j in items for v in j["answers"]],
                    observations=[dict(scope="instrument",status=j["status"],outcome=j["answers"])
                                  for j in items])
    def clocks(items):
        return [{k:j[k] for k in ("duration","write_s","status")} for j in items]
    for (sig,block,side,field),items in sets.items():
        width={"S":4,"D":2}[side]
        a=[j for j in items if len(j["sources"])==1]
        b=[j for j in items if len(j["sources"])>1]
        if (len(a)!=width or len(b)!=1 or len(a)+len(b)!=len(items)
                or [j["sources"][0] for j in a]!=b[0]["sources"]
                or len({k[0] for k in b[0]["sources"]})!=width):
            raise ValueError("Missing or unmatched photo panels")
        x,y=stack(a),stack(b)
        same=x["status"]==y["status"]=="complete" and x["values"]==y["values"]
        if side=="S":
            series.append(dict(shape=sig,block=block,field=field,disagreement=not same,
                               each=[x],together=[y]))
        else:
            # Only timing and consistency travel to a new layout. No tag
            # string, numeric target or photo fingerprint is a feature.
            detail.append(dict(shape=sig,block=block,field=field,agree=same,
                               each=clocks(a),together=clocks(b)))
        for j in items:
            values=j["answers"] if side=="S" else [True for _ in j["answers"]]
            services.append(dict(shape=sig,block=block,field=field,n=len(j["sources"]),
                            status=j["status"],outcome=values,duration=j["duration"],
                            write_s=j["write_s"],rank=0))
    return dict(series=series,detail=detail,services=services)


def calibration(old,bank,schema,options):
    """At a new service shape do not import speeds from the old input.

    A conservative migration can elect to retain the *old instrument* for
    a field without paired support, in which case its old timing still applies.
    """
    if not options.get("scalar_camera") or not isinstance(schema,Inspection):
        return old
    enabled=options.get("scalar_shapes")
    selected={f:shape(schema,f) for f in (schema.first,schema.second)
              if enabled is None or shape(schema,f) in enabled}
    accept=lambda v:v["field"] in selected and v["shape"]==selected[v["field"]]
    result=dict(old)
    result["two_views"]=([v for v in old["two_views"] if v["field"] not in selected]+
                         [v for v in bank["services"] if accept(v)])
    if schema.first in selected:
        result["stage_series"]=[v for v in bank["series"] if accept(v)]
        result["series"]=[]
    result["detail_pairs"]=[v for v in bank["detail"] if accept(v)]
    result["camera_shapes"]=selected
    return result


def matched(bank,minimum):
    counts=defaultdict(set)
    for v in bank["series"]+bank["detail"]:
        counts[v["shape"]].add(v["block"])
    return tuple(sorted(k for k,v in counts.items() if len(v)>=minimum))
