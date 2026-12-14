"""After-flight audit of voluntary paired close-ups. Never runs in a policy."""
from math import isfinite

RIGHTS={"on_order":"any_released","on_owed":"on_return","on_pair":"released_pair"}


def resource_check(choice,prior,losses,body,opt,slots,until,motion):
    """Independent enumeration of all repairs, even out-of-order retries."""
    from itertools import product
    p=choice["proof"]
    groups=p["packets"]
    order=list(choice["pending"])
    first=choice["at"]
    if (not 0<=losses<=3 or type(p["miss_allowance"]) is not int or p["miss_allowance"]!=losses
            or prior["conflict"] or prior["violations"] or not p["extra_confirmation"]
            or len(order)!=len(set(order)) or set(prior["remaining"])!=set(order)
            or not order or not all(k.startswith("D") for k in order) or first!=order[0]
            or not groups or not all(len(g) in (1,2) for g in groups)
            or list(groups[0])!=[first,choice["target"]]):
        raise ValueError("Unverified remaining fields or repair allowance")
    if choice["why"]=="reassigned-pair":
        if choice["target"] not in order[2:] or choice["original_target"]!=order[1] or choice.get("via"):
            raise ValueError("Invalid alternative partner")
        order.remove(choice["target"])
        order.insert(1,choice["target"])
    if order!=[k for g in groups for k in g]:
        raise ValueError("Missing or repeated scheduled field")
    def legs(a,b):
        return 0 if a==b else 1+abs(int(a[1:])-int(b[1:]))
    def worst(at,i,left):
        if i==len(groups):
            return 0
        group=tuple(groups[i])
        paid=sum(legs(k,l) for k,l in zip((at,)+group,group))
        vals=[]
        for n in range(left+1):
            for failures in product(group,repeat=n):
                stops=(group[-1],)+failures
                extra=sum(legs(k,l) for k,l in zip(stops,stops[1:]))
                vals.append(extra+worst(stops[-1],i+1,left-n))
        return paid+max(vals)
    count=worst(first,0,losses)
    nm,np,nr,nh,nc=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    sends=len(groups)+losses+1
    seconds=count*(nm+nc)+(len(order)+losses)*(np+nc)+sends*(nr+nc)+nh+2*nc
    flight=count*nm+nh
    t=choice["t"]
    used=sum(b-a for a,b,k,_ in body if k=="move" and b<=t)
    if (p["legs"]!=count or p["sends"]!=sends or p["seconds"]!=seconds or p["motion"]!=flight
            or sends>slots-choice["step"]+1 or seconds>=until-t or flight>=motion-used):
        raise ValueError("Incomplete suffix or impossible joint budget")
    if choice["why"] in ("joint-continuation","reassigned-pair"):
        need=choice.get("necessity") or {}
        if (need.get("remaining")!=slots-choice["step"]+1 or need.get("losses")!=losses
                or need.get("confirmation")!=1 or need.get("readings")!=len(groups)
                or not need["remaining"]<need.get("first_single_minimum",0)<=len(order)+losses+1):
            raise ValueError("Unsubstantiated slot requirement")


def validate(log,calls,body,opt,*,slots,until,motion,strict):
    if not opt.get("guarded_detail_route"):
        return []
    def events(key):
        items=[e for e in log if e["event"]==key]
        pairs={r.get("step",r.get("call")):r for r in items}
        if len(items)!=len(pairs):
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
    if opt.get("guarded_pair_leg"):
        for bind in (e for e in log if e["event"]=="attached-scan" and e["why"]=="bound"):
            i=bind["step"]
            if i>len(calls) and not strict:
                continue
            if any(bind["t"]<=a<calls[i-1]["return_monotonic_seconds"] for a,_,_,_ in body):
                raise ValueError("All remaining ID sources were already pending")
    repairs=events("detail-repair")
    raw={}
    issued=set()
    legs=set()
    leg_allowed=False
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
                leg_allowed=False
            else:
                raw.update({k:work[k] for k in RIGHTS if k in work})
                if "on_pair_leg" in work:
                    leg_allowed=work["on_pair_leg"]=="released_leg"
                if any(k in work and work[k]!=value for k,value in RIGHTS.items()):
                    leg_allowed=False
        v=journal.get(i) or {}
        if (raw==RIGHTS and all(v.get(k) is True for k in RIGHTS)
                and not reply.get("report") and action.get("immediate",False) is False):
            issued.add(i)
            if leg_allowed and v.get("on_pair_leg") is True:
                legs.add(i)
    if (any(i-1 not in issued for i in set(sent)|attached|set(started)) or
            any(i not in issued or (calls[i-1]["output"].get("action") or {})!={"type":"record"}
                for i in repairs) or set(decided)-set(started) or set(restored)-set(started)):
        raise ValueError("No active pair or repair consent")
    settled=events("detail-receipt")
    facts=events("receipt")
    launched=events("id-leg-start")
    resolved=events("id-leg-continued")
    undone=events("id-leg-restore")
    cancelled=events("id-leg-cancelled")
    arrived=events("id-leg-end")
    confirmed=events("id-leg-restored")
    quotes=events("id-leg-choice")
    if set(confirmed)-set(undone):
        raise ValueError("Spurious restoration")
    if (set(resolved)&set(undone) or (set(resolved)|set(undone)|set(cancelled)|set(arrived))-set(launched)):
        raise ValueError("Ambiguous pending movement")
    for step,event in launched.items():
        if (not opt.get("guarded_pair_leg") or not opt.get("pair_motion")
                or step-1 not in legs or step not in sent or event["target"] not in facts[step-1]["remaining"]
                or event["target"] in (event["first"],event["origin"])
                or cleared.get("S"+event["target"][1:],float("inf"))>event["t"]):
            raise ValueError("No authority for a pending leg")
        if step in cancelled:
            if (step in arrived or step in undone or step in resolved or cancelled[step]["t"]<event["t"]
                    or any(event["t"]<=q[0]<=cancelled[step]["t"] for q in body)):
                raise ValueError("Cancelled leg credited")
            continue
        if step not in arrived or step not in resolved and step not in undone:
            if strict:
                raise ValueError("No settlement of pending motion")
            continue
        answer=calls[step-1]
        receipt=answer["return_monotonic_seconds"]
        quote=quotes.get(step) or {}
        payment=quote.get("proof") or {}
        if (not payment.get("ok") or quote.get("selected")!="travel" or
                any(quote.get(k)!=event[k] for k in ("origin","target","first","via"))
                or quote["t"]>event["t"] or payment["sends"]>slots-step
                or payment["seconds"]>=until-event["t"]
                or payment["motion"]>=motion-sum(b-a for a,b,k,_ in body if k=="move" and b<=event["t"])):
            raise ValueError("Unfunded provisional movement")
        actual=next((p for p in body if p[0]>=event["t"]),None)
        dest=event["via"] if event["via"]==event["target"] else "via-"+event["via"]
        if (not actual or actual[2:]!=("move",dest) or not event["t"]<=actual[0]<actual[1]<=arrived[step]["t"]
                or actual[0]>=receipt or any(q[2]=="photo" and event["t"]<=q[0]<receipt for q in body)):
            raise ValueError("Unexpected early flight or third photograph")
        if step in resolved:
            if (step not in legs or not {event["first"],event["origin"]}<=set(facts[step]["accepted"])
                    or resolved[step]["t"]<max(receipt,actual[1]) or resolved[step]["target"]!=event["target"]):
                raise ValueError("No confirmed next step")
        else:
            from .arrival import matches
            if step not in confirmed:
                if strict:
                    raise ValueError("Missing verified restoration")
                continue
            restore=confirmed[step]
            t=undone[step]["t"]
            end=restore["t"]
            back=[p for p in body if p[0]>=actual[1] and p[0]<end]
            seen={"via-"+k for a,b,mode,k in body if b<=event["t"] and mode=="photo" and k.startswith("S")}
            before_next=(calls[step].get("dispatched_monotonic_seconds",float("inf"))
                         if len(calls)>step else float("inf"))
            if (not back or len(back)>payment["restore_legs"] or back[-1][2:]!=("move",event["origin"])
                    or any(k not in seen or mode!="move" for _,_,mode,k in back[:-1])
                    or any(a<t or b>end or a>=b for a,b,_,_ in back)
                    or t<max(receipt,actual[1]) or end>=before_next or restore["origin"]!=event["origin"]
                    or restore["actual"].get("station")!=event["origin"]
                    or not matches(restore["actual"],restore["goal"])):
                raise ValueError("Unverified recovery path or changed work before restoration")
    lost=events("detail-loss")
    changed=events("detail-partner-change")
    allowance={}
    left=3
    for i,q in enumerate(calls,1):
        allowance[i]=left
        if i not in facts or i-1 not in facts:
            continue
        due=set(facts[i-1]["remaining"])
        if not due or not all(k.startswith("D") for k in due):
            continue
        data=q.get("input") or {}
        pair=(sent.get(i) or {}).get("fields") or data.get("pending_details",[])
        query=[x["station"] for x in pair] or [((data.get("pending_recheck") or
                    data.get("geometry") or data).get("station"))]
        count=len(due.intersection(query).intersection(facts[i]["remaining"]))
        left-=count
        if i in lost and (lost[i]["consumed"]!=count or not count or lost[i]["allowance"]!=left):
            raise ValueError("Wrong repair balance")
    for i,v in repairs.items():
        if i not in sent and i not in attached:
            raise ValueError("A later single receipt cannot renew the permission")
        batch=settled.get(i) or {}
        accepted=batch.get("accepted",[])
        missed=list(batch.get("missing",[]))
        if (accepted!=[v["origin"]] or missed!=[v["target"]] or v["origin"]==v["target"]
                or v["origin"] not in facts[i]["accepted"] or v["target"] not in facts[i]["remaining"]
                or v["target"] in facts[i]["accepted"] or not facts[i]["t"]<=batch["t"]<=v["t"]):
            raise ValueError("No uniquely bound omission in the current pair")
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
        resource_check(choice,facts[n-1],allowance.get(n,left),body,opt,slots,until,motion)
        a=choice["at"]
        b=choice["target"]
        if choice["why"]=="reassigned-pair":
            alt=changed.get(n) or {}
            if (alt.get("origin")!=a or alt.get("selected")!=b or alt.get("pending")!=choice["pending"]
                    or alt.get("previous")!=choice["original_target"] or alt.get("mode") not in ("via","unsupported")
                    or alt["t"]>choice["t"] or alt["misses"]!=choice["proof"]["miss_allowance"]):
                raise ValueError("No evidence of admitted partner change")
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
            left=proof["misses"]
            if type(left) is not int or not 0<=left<=3 or left!=choice["proof"]["miss_allowance"]:
                raise ValueError("Invalid remaining repair allowance")
            for branch,legs,questions,shots in (("complete",(1+left)*hop,2+left,2+left),
                                                ("restore",1+reverse+hop,3+left,3+left)):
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
