"""Post-seal audit only. No runtime access to a referee or future clocks."""


def moved_to(q,target):
    answer=q.get("output") or {}
    action=answer.get("action") or {}
    from .mobile import resolve_station
    poses=q.get("input",{}).get("scene_conditions",{}).get("service_poses",{})
    return (isinstance(action,dict) and action.get("type")=="move" and
        action.get("immediate",False) is False and not answer.get("report")
        and (action.get("goal")==target or target in poses and resolve_station(action.get("goal"),poses)==target))


def replay_order(i,calls,receipts,work,decision,chosen,view,policy,strict):
    """Reconstruct permission, payment and next feedback independently."""
    from .arrival import matches
    from .intent import Intention
    from .mobile import State,claims,fields_in
    from .released_order import capacity
    sites=tuple(receipts[i]["offer"])
    state=Intention()
    facts={}
    for step in range(1,i+1):
        reply=calls[step-1]["output"]
        r=receipts[step]
        for record in claims(reply):
            for k,val in fields_in(record,sites):
                if k not in r["accepted"] or record.get("evidence_image_id") not in r["source_ids"]:
                    continue
                if k in facts and facts[k]!=val:
                    raise ValueError("Conflicting release")
                facts[k]=val
        previous=state
        state=previous.update(sites,reply,facts,r.get("conflict"))
        flags=work[step]
        if (tuple(flags["scope"])!=state.order or state.on_record!=flags["local"]
                or state.on_finish!=flags["finish"] or state.on_owed!=flags.get("on_owed")
                or state.on_order!=flags.get("on_order") or r["violations"] or r["conflict"]):
            raise ValueError("Raw reply does not supply recorded grants")
    if (not state.on_order or not state.on_owed or state!=previous or state.order!=sites
            or set(facts)!=set(sites) or len(set(sites))!=len(sites)):
        raise ValueError("Incomplete or changed actual order authority")
    s=State(sites,facts,view,0.,decision["left_s"],decision["left_sends"],0,decision["left_motion"])
    if (capacity(s,chosen,policy)!=decision["proof"] or not decision["proof"]["ok"]
            or decision.get("due")!=s.work()):
        raise ValueError("Joint capacity reconstruction differs")
    if i>=len(calls):
        if strict:
            raise ValueError("Missing new observation after order change")
        return
    data=calls[i]["input"]
    recent=(data.get("recent_actions") or [{}])[-1]
    goal=data["scene_conditions"]["service_poses"][chosen]
    feedback=recent.get("feedback") or {}
    if (recent.get("action")!={"type":"move","goal":chosen}
            or feedback.get("ok") is not True or feedback!=data.get("last_tool_feedback")
            or not {"position","yaw"}<=set(feedback) or not matches(feedback,goal)
            or data["geometry"].get("station")!=chosen or not matches(data["geometry"],goal)):
        raise ValueError("The actual order did not enter the next GPT observation")


def verify(log,timings,body,grade,receipts,calls,opt=None):
    entries={}
    for e in log:
        if e["event"].startswith("packet-stage-"):
            part=e["event"][13:]
            slot=entries.setdefault(e["step"],{})
            if part in slot:
                raise ValueError("Duplicate packet transfer event")
            slot[part]=e
    work={e["call"]:e for e in log if e["event"]=="work-update"}
    result=[]
    for i,row in entries.items():
        pick=row.get("choice")
        if not pick or "start" not in row and len(row)>1:
            raise ValueError("No transfer proposal")
        if "start" not in row:
            continue
        action=row["start"]
        at,via,target=(action[k] for k in ("at","via","target"))
        t,stop=timings[i]
        inputs=calls[i-1]["input"]
        names={e["station"]:e["image_id"] for e in inputs["pending_surveys"]}
        old=receipts[i-1]
        needed=[k for k in old["remaining"] if k.startswith("S")]
        old_site="S"+target[1:]
        before=work[i-1]
        proposal=next((e for e in log if e["event"]=="postponed" and e["step"]==i-1 and
             e.get("reason")=="confirmed-forward-sweep" and e["site"]==target),None)
        released=any(j<i and old_site in r["accepted"] and any(
             f.get("object_id")==old_site and f["evidence_image_id"] in r["source_ids"]
             and (f.get("facts") or {}).get("cracked") is True
             for f in (calls[j-1].get("output") or {}).get("records",[]))
             for j,r in receipts.items())
        proof=pick["proof"]
        if (not proposal or not released or not before["on_owed"] or old["conflict"] or old["violations"]
                or target not in old["remaining"] or via not in old["offer"] or target[0]!="D"
                or not moved_to(calls[i-2],target) or not old["t"]<=proposal["t"]<=t
                or len(names)!=len(inputs["pending_surveys"]) or list(names)!=needed
                or not 2<=len(names)<=3 or len(set(names.values()))!=len(names) or at!=needed[-1]
                or not t<=pick["t"]<=action["t"] or pick["selected"]!="stage" or not proof["ok"]
                or proof["seconds"]>=pick["left_s"] or proof["motion"]>=pick["left_motion"]
                or proof["sends"]>pick["left_sends"]
                or any(e[k]!=action[k] for e in row.values() for k in ("at","via","target"))
                or not any(v[2:]==("photo",via) and v[1]<t for v in body)):
            raise ValueError("Missing conditional transfer release, budget or attachment")
        for k in names:
            if not any(v["event"]=="sweep-spare" and v["site"]==k and
                       v["exposure"]==pick["exposures"][k] and v["original"]!=v["exposure"]
                       and v["t"]<=pick["t"] for v in log):
                raise ValueError("Spare credit without a distinct camera event")
        if "cancel" in row:
            if set(row)!={"choice","start","cancel"}:
                raise ValueError("Cancelled flight also executed")
            continue
        leg=next((x for x in body if x[0]>=action["t"]),None)
        if not grade["strict"] and ("landed" not in row or not leg):
            continue
        if (not leg or leg[2:]!=("move","via-"+via) or leg[1]>row["landed"]["t"]
                or len(set(row).intersection(("continued","redirect","reordered","failed","return")))!=1 or
                "restored" in row and "return" not in row):
            raise ValueError("Disputed approach or missing resolution")
        decisions=[x for x in log if x["event"]=="landed-order" and x["step"]==i]
        if decisions:
            if len(decisions)!=1 or not opt or not opt.get("price_future_order"):
                raise ValueError("Unregistered on-arrival decision")
            info=decisions[0]
            actual=row.get("reordered",{}).get("requested")
            if (not max(receipts[i]["t"],leg[1],stop)<=info["checked"]<=info["t"]
                    or info["compute_s"]<0 or info["suggested"]!=target
                    or info["selected"]!=(None if "failed" in row else actual or target)
                    or (info["compute_s"]>opt["compute_ms"]/1000. and
                        (actual or info["why"]!="calculation-limit"))):
                raise ValueError("Arrival decision was not settled")
        if "failed" in row:
            if (grade["strict"] or not decisions or i<len(calls) or
                    decisions[0]["t"]>row["failed"]["t"] or
                    decisions[0]["proposed"]!=row["failed"]["requested"]):
                raise ValueError("Unconfirmed movement cannot support a later read")
            result.append(dict(step=i,via=via,target=target,delivered=False,restored=False,
                          unconfirmed=True,overlap_s=max(0.,min(leg[1],stop)-leg[0])))
            continue
        redirected="redirect" in row
        reordered="reordered" in row
        keep=reordered or redirected or "continued" in row
        delivered=False
        if keep:
            same=all(work[i].get(k)==before.get(k) for k in ("scope","on_owed","on_order","local","finish"))
            claims=(calls[i-1].get("output") or {}).get("records",())
            added={"D"+k[1:] for k,name in names.items() if any(
                z.get("object_id")==k and z.get("evidence_image_id")==name
                and (z.get("facts") or {}).get("cracked") is True for z in claims)}
            due={k for k in old["remaining"] if k.startswith("D")}|added
            event=row["reordered"] if reordered else row["redirect"] if redirected else row["continued"]
            destination=event.get("requested") if (redirected or reordered) else target
            if reordered:
                checks=[x for x in log if x["event"]=="landed-order" and x["step"]==i]
                if len(checks)!=1:
                    raise ValueError("Missing or duplicated on-arrival decision")
                item=checks[0]
                certificate=item.get("proof") or {}
                first=next((m for m in body if m[0]>=leg[1]),None)
                bound=item["sources"]
                valid=all(any(k in r["accepted"] and bound[d] in r["source_ids"] and j<=i and
                        any(z.get("object_id")==k and z.get("evidence_image_id")==bound[d]
                         and z.get("facts",{}).get("cracked") is True
                         for z in calls[j-1]["output"].get("records",()))
                        for j,r in receipts.items())
                        for d in bound for k in ("S"+d[1:],))
                if (not opt or not all(opt.get(k) for k in ("rejoin_on_reply","renew_return_budget",
                       "released_order","price_future_order","packet_stage"))
                        or opt.get("disable_released_order") or not before.get("on_order")
                        or not work[i].get("on_order") or not work[i]["on_owed"]
                        or added!={destination} or due!={target,destination} or len(due)!=2
                        or not valid or set(bound)!=due or len(set(bound.values()))!=2
                        or item.get("selected")!=destination or item["suggested"]!=target
                        or item["at"]!=at or item["via"]!=via or not certificate.get("ok")
                        or certificate.get("order")!=[destination,target]
                        or not 6<=certificate["sends"]<=item["left_sends"]
                        or not 0<certificate["motion"]<item["left_motion"]
                        or not 0<certificate["seconds"]<item["left_s"]
                        or not 0<=item["compute_s"]<=opt["compute_ms"]/1000.
                        or not max(receipts[i]["t"],leg[1],stop)<=item["checked"]==event["began"]
                        or not first or first[2:]!=("move",destination)
                        or not event["began"]<=first[0]<=first[1]<=item["t"]<=event["t"]
                        or any(k=="photo" and leg[1]<=l<event["t"] for l,_,k,_ in body)):
                    raise ValueError("Unverified or unpaid released order after approach")
                replay_order(i,calls,receipts,work,item,destination,via,opt,grade["strict"])
            if redirected:
                checks=[x for x in log if x["event"]=="return-join-check" and x["step"]==i]
                first=next((m for m in body if m[0]>=leg[1]),None)
                if (not opt or not opt.get("packet_stage") or not opt.get("rejoin_on_reply")
                        or opt.get("disable_redirection") or destination not in added or target not in due
                        or destination==target or len(checks)!=1 or not checks[0]["eligible"]
                        or checks[0]["requested"]!=destination or checks[0]["via"]!=via
                        or checks[0]["target"]!=target or checks[0]["at"]!=at
                        or not 0<=checks[0]["compute_s"]<=opt["compute_ms"]/1000.
                        or not max(receipts[i]["t"],stop,leg[1])<=checks[0]["t"]<=event["began"]
                        or not first or first[2:]!=("move",destination)
                        or not event["began"]<=first[0]<=first[1]<=event["t"]):
                    raise ValueError("Unverified first leg after a changed order")
            if (not same or event["sources"]!=names or not moved_to(calls[i-1],target if reordered else destination)
                or set(event.get("added",()))!=added
                or set(event["owed"])!=due or set(receipts[i]["remaining"])!=due
                or event["t"]<max(receipts[i]["t"],leg[1],stop) or
                receipts[i]["violations"] or receipts[i]["conflict"] or
                any(k not in receipts[i]["accepted"] or name not in receipts[i]["source_ids"] or
                    not any(z.get("object_id")==k and z.get("evidence_image_id")==name
                       and (z.get("facts") or {}).get("cracked") is ("D"+k[1:] in added) for z in claims)
                    for k,name in names.items())):
                raise ValueError("Prospective leg adopted without the actual reply")
            proof=grade["evidence"]
            dest=proof.get(destination,{})
            delivered=bool(grade["strict"] and all(proof.get(k,{}).get("call")==i
                 and proof[k]["source"]==name for k,name in names.items())
                 and all(proof.get(k,{}).get("call",0)>i and proof[k]["camera"]>stop for k in due)
                 and dest.get("call",0)>i and dest["camera"]>event["t"] and leg[0]<stop)
            # A valid answer may cite a fresh repeat after an omitted ID.
            # Guard the first photograph independently of the final exposure.
            if delivered:
                earlier=[v for v in body if v[2]=="photo" and leg[0]<v[0]<dest["camera"]]
                if earlier:
                    head=earlier[0]
                    if head[3]!=destination or head[0]<event["t"] or not any(
                            v[2:]==("move",destination) and leg[1]<=v[0]<=v[1]<=head[0] for v in body):
                        raise ValueError("Unreleased or unrelated first exposure")
                    # Later repairs can yield an accepted report without
                    # proving adoption of the first attempt.
                    delivered=False
        else:
            end=row.get("restored",{}).get("t")
            if grade["strict"] or end is not None:
                if (not end or row["return"]["t"]<leg[1] or
                        not any(q[2:]==("move",at) and row["return"]["t"]<=q[0]<=q[1]<=end for q in body)
                        or end>timings.get(i+1,(float("inf"),))[0] or
                        any(q[2]=="photo" and leg[0]<q[0]<end for q in body)):
                    raise ValueError("Unverified physical reversal")
        result.append(dict(step=i,via=via,target=target,delivered=delivered,restored="restored" in row,
                **({"redirected":destination} if redirected else {}),
                **({"reordered":destination} if reordered else {}),
                overlap_s=max(0.,min(leg[1],stop)-leg[0])))
    return result
def verify_intervening(log,timings,body,grade,receipts,calls,opt):
    """Only claim early work if the exact exposure appears in the final report."""
    work={e["call"]:e for e in log if e["event"]=="work-update"}
    bids={e["step"]:e for e in log if e["event"]=="selection" and e.get("inserted")}
    events={}
    for v in log:
        if not v["event"].startswith("intervening-"):
            continue
        group=events.setdefault(v["step"],{})
        if v["event"] in group or v["step"] not in bids:
            raise ValueError("Unbound intervening action")
        group[v["event"]]=v
    out=[]
    for i,pick in bids.items():
        prev=receipts[i-1]
        before=work[i-1]
        data=pick["inserted"]
        site,from_site,old=pick["target"],pick["at"],data["from_target"]
        t,end=timings[i]
        p=pick["proof"]
        if (not opt.get("many_order") or not opt.get("insert_ready") or opt.get("disable_many_order")
                or not before.get("many_order") or not before["on_order"] or not before["on_owed"]
                or set(prev["remaining"])!=set(pick["pending"]) or prev["violations"] or prev["conflict"]
                or prev["t"]>t or pick["t"]<t or any(k[0]!="D" for k in prev["remaining"])
                or any(k not in prev["remaining"] for k in (from_site,site,old))
                or not int(from_site[1:])<int(site[1:])<int(old[1:])
                or data["admission"]!="goal_unobserved" or site!=data["site"] or not p["ok"]
                or p["sends"]>data["slots"] or p["seconds"]>=data["remaining"]
                or p["motion"]>=data["motion_left"] or p["sends"]!=len(prev["remaining"])+3):
            raise ValueError("Unfunded or unlicensed intervening order")
        for dest in (site,from_site,old):
            label="S"+dest[1:]
            if not any(j<i and label in v["accepted"] and any(q.get("object_id")==label
                    and q.get("evidence_image_id") in v["source_ids"] and q.get("facts",{}).get("cracked") is True
                    for q in (calls[j-1].get("output") or {}).get("records",())) for j,v in receipts.items()):
                raise ValueError("Unreleased detail in proposed order")
        e=events.get(i,{})
        arrival=e.get("intervening-arrived")
        adopted=e.get("intervening-adopt")
        restored=e.get("intervening-restored")
        if not arrival:
            if e:
                raise ValueError("No actual arrival")
            continue
        motion=next((v for v in body if v[0]>=pick["t"]),None)
        if (not motion or motion[2:]!=("move",site) or motion[1]>arrival["t"]
                or bool(adopted)==bool(restored) and (grade["strict"] or adopted)):
            raise ValueError("Ambiguous intervening arrival")
        delivered=False
        if adopted:
            cur=receipts[i]
            q=calls[i-1]
            request=q["input"]
            action=q["output"]["action"]
            if (adopted["t"]<max(end,cur["t"],arrival["t"]) or cur["conflict"] or cur["violations"]
                    or from_site not in cur["accepted"] or site not in cur["remaining"]
                    or not all(work[i].get(k)==before.get(k) for k in ("scope","on_order","on_owed","local","finish"))
                    or adopted["source"]!=request["current_image_id"] or adopted["source"] not in cur["source_ids"]
                    or set(cur["remaining"])!=set(prev["remaining"])-{from_site}
                    or action.get("immediate",False) is not False or q["output"].get("report")
                    or action!={"type":"record"} and (adopted["requested"] not in cur["remaining"]
                        or not moved_to(q,adopted["requested"]))):
                raise ValueError("Lost obligation or revoked intervening authority")
            proof=grade["evidence"].get(site,{})
            delivered=bool(grade["strict"] and motion[0]<end and proof.get("call",0)>i
                 and proof["exposure"]==adopted["exposure"] and proof["camera"]>=motion[1]
                 and any(x["step"]==i and x["key"]==site for x in grade["adopted"]))
        if restored:
            reverse=e.get("intervening-return")
            if not reverse or not any(v[2:]==("move",from_site)
                    and reverse["t"]<=v[0]<=v[1]<=restored["t"] for v in body):
                raise ValueError("Missing reverse movement")
        out.append(dict(step=i,site=site,origin=from_site,adopted=bool(adopted),delivered=delivered,
                        restored=bool(restored),movement_overlap_s=max(0.,min(motion[1],end)-motion[0])))
    return out
