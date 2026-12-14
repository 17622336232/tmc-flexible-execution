"""After-flight audit of voluntary paired close-ups. Never runs in a policy."""
from math import isfinite

RIGHTS={"on_order":"any_released","on_owed":"on_return","on_pair":"released_pair"}


def validate(log,calls,body,opt,*,slots,until,motion,strict):
    if not opt.get("guarded_detail_route"):
        return []
    def events(key):
        items=[e for e in log if e["event"]==key]
        pairs={r.get("step",r.get("call")):r for r in items}
        if key!="detail-repair" and len(items)!=len(pairs):
            raise ValueError("Repeated intervention")
        return pairs
    journal=events("work-update")
    proposed=events("detail-choice")
    started=events("detail-route-start")
    decided=events("detail-route-check")
    restored=events("detail-route-restored")
    sent=events("detail-input")
    bindings=events("detail-route-saved")
    attached={r["step"] for r in log if r["event"]=="attached-scan" and r["why"]=="bound"}
    repairs=events("detail-repair")
    raw={}
    issued=set()
    cleared={}
    for i,query in enumerate(calls,1):
        reply=query.get("output") or {}
        action=reply.get("action") or {}
        for r in reply.get("records",[]) or []:
            if isinstance(r,dict) and (r.get("facts") or {}).get("cracked") is True:
                cleared.setdefault(r.get("object_id"),query["return_monotonic_seconds"])
        if "work" in reply:
            work=reply["work"]
            if not isinstance(work,dict):
                raw={}
            else:
                raw.update({k:work[k] for k in RIGHTS if k in work})
        v=journal.get(i) or {}
        if (raw==RIGHTS and all(v.get(k) is True for k in RIGHTS)
                and not reply.get("report") and action.get("immediate",False) is False):
            issued.add(i)
    if (any(i-1 not in issued for i in set(sent)|attached|set(started)) or
            any(i not in issued or (calls[i-1]["output"].get("action") or {})!={"type":"record"}
                for i in repairs) or set(decided)-set(started) or set(restored)-set(started)):
        raise ValueError("No active pair or repair consent")
    rows=[]
    for n in sorted(set(started)|set(sent)):
        choice=proposed.get(n,{})
        if choice.get("selected")!="combine" or not choice.get("proof",{}).get("ok"):
            raise ValueError("No selected pair")
        start=started.get(n)
        if n not in sent and n not in restored and not strict:
            continue
        if n not in sent and n not in restored or n in sent and n in restored:
            raise ValueError("No unique transfer resolution")
        end=bindings[n] if n in sent else restored[n]
        a=choice["at"]
        b=choice["target"]
        via=choice["via"]
        consumer=next((x for x in body if x[0]>=choice["t"]),None)
        if (end["origin"]!=a or (end.get("site") or end.get("target"))!=b
                or end["via"]!=via or bool(start)!=bool(via) or not consumer
                or any(cleared.get("S"+k[1:],float("inf"))>choice["t"] for k in (a,b))):
            raise ValueError("Inconsistent target or release")
        last=b if n in sent else a
        segments=[x for x in body if choice["t"]<=x[0] and x[1]<=end["t"]]
        expected=([("move","via-"+via)] if via else [])+[("move",last),("photo",last)]
        if [x[2:] for x in segments]!=expected:
            raise ValueError("Mismatched physical stages")
        if n in sent:
            ev=sent[n]
            if (not choice["t"]<end["t"]<=ev["t"] or end["exposure"]!=choice["first"]
                    or [end["exposure"],end["second"]]!=ev["exposures"]
                    or ev["fields"][0]["image_id"]!=end["source"]):
                raise ValueError("Lost pair provenance")
        elif end["previous"]!=choice["first"] or end["replacement"]==end["previous"]:
            raise ValueError("No new observation after withdrawal")
        if via:
            proof=start["proof"]
            check=decided[n]
            via_visits=[p for p in body if p[1]<=choice["t"] and p[2:]==("photo",via)]
            if (not via_visits or start["origin"]!=a or start["target"]!=b or start["via"]!=via
                    or check["via"]!=via or check["next"]!=last
                    or not choice["t"]<=start["t"]<=segments[0][0]<=segments[0][1]<=check["t"]<=segments[1][0]):
                raise ValueError("Unverified intermediate arrival")
            # Independent, closed form for two items. Three alternating
            # omissions can require four switches. Failure before the
            # second exposure costs undo + new origin photo + six asks.
            m,c,p,s,h=(opt[k+"_bound"] for k in ("move","check","photo","service","home"))
            hop=abs(int(a[1:])-int(b[1:]))+1
            reverse=abs(int(via[1:])-int(a[1:]))+1
            branches={}
            for branch,legs,questions,shots in (("complete",4*hop,5,5),("restore",1+reverse+hop,6,6)):
                branches[branch]=dict(seconds=legs*(m+c)+shots*(p+c)+questions*(s+c)+h+2*c,
                    motion=legs*m+h,sends=questions)
            used=sum(y-x for x,y,z,_ in body if z=="move" and y<=start["t"])
            high={k:max(q[k] for q in branches.values()) for k in ("seconds","motion","sends")}
            if (proof!=choice["contingency"] or proof["branches"]!=branches or
                    not proof["ok"] or any(proof[k]!=v or not isfinite(v) for k,v in high.items())
                    or high["seconds"]>=until-start["t"] or high["motion"]>=motion-used
                    or high["sends"]>slots-(n-1)):
                raise ValueError("Incomplete transfer and recovery reserve")
        rows.append(dict(step=n,via=via,restored=n in restored))
    return rows
