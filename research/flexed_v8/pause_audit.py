"""Read-only verification of priority returns and reused, later-published fronts.

This checker consumes the archived controller inputs, original camera
index and body intervals. It is not visible to the live decision maker.
"""
from math import isfinite
from .mobile import State,resolve_station,shell
from .intent import Intention,local_grant
from .arrival import matches
from .frontier_batches import catalogue


def audit(journal,calls,frames,aliases,body,opt,*,limit,motion,deadline,strict):
    def events(key):
        return [r for r in journal if r["event"]==key]
    def one(key,step):
        records=[r for r in events(key) if r.get("step",r.get("call"))==step]
        if len(records)!=1:
            raise ValueError("Missing or repeated "+key)
        return records[0]
    def command(i):
        q=calls[i-1]
        a=(q.get("output") or {}).get("action") or {}
        return a.get("type"),resolve_station(a.get("goal"),goals),a.get("immediate",False)
    def now(i):
        return calls[i-1]["return_monotonic_seconds"]
    def issued(i):
        return calls[i-1]["dispatched_monotonic_seconds"]
    def photo(pic,k):
        original=frames[pic]
        if (original["key"]!=k or original["epoch"]!=epoch or not matches(original,goals[k]) or
                not 0<original["camera_begin"]<=original["received"] or
                not original["ros_stamp"]>original["after"]):
            raise ValueError("Unverified recorded photo")
        return original
    def evidence(i,label,k):
        q=calls[i-1]
        a=aliases[label]
        raw=photo(a["exposure"],k)
        names=[x["image_id"] for x in q["input"]["recent_images"]]+[q["input"]["current_image_id"]]
        if (names.count(label)!=1 or len(names)!=len(q["image_sha256"])
            or q["image_sha256"][names.index(label)]!=raw["sha256"] or raw["received"]>=issued(i)
            or any(raw[x]!=a[x] for x in ("sha256","camera_begin","received","epoch","key"))):
            raise ValueError("Unbound camera attachment")
        return a["exposure"]
    changes=[x for x in events("postponed") if x.get("reason")=="confirmed-forward-sweep"]
    pauses=events("sweep-pause")
    joins=events("sweep-rejoin")
    if not changes and not pauses and not joins:
        return {}
    if not opt.get("strict_sweep_receipt") or not calls:
        raise ValueError("No declared receipt policy")
    scene=calls[0]["input"]["scene_conditions"]
    epoch=scene["state_version"]
    goals=scene["service_poses"]
    sites=tuple(k for k in goals if k.startswith("S"))
    facts={}
    known={}
    intents={0:Intention()}
    sources={}
    relevant={e["step"] for e in changes+pauses+joins}
    if len(relevant)!=len(changes)+len(pauses)+len(joins):
        raise ValueError("Duplicated arrival decision")
    for i in range(1,max(relevant)+1):
        if i>len(calls) or calls[i-1].get("error"):
            if strict:
                raise ValueError("Missing service at continuation")
            break
        q=calls[i-1]
        out=q.get("output") or {}
        inp=q["input"]
        rec=one("receipt",i)
        if (inp["scene_conditions"].get("dynamic") is not False
                or inp["scene_conditions"]["state_version"]!=epoch
                or inp["scene_conditions"]["service_poses"]!=goals
                or now(i)>rec["t"] or rec["conflict"] or rec["violations"]):
            raise ValueError("Changed permission state")
        for k in rec["accepted"]:
            field="cracked" if k.startswith("S") else "asset_id"
            lines=[r for r in out.get("records",[]) if r.get("object_id")==shell(k)
                   and field in r.get("facts",{})]
            if not lines:
                raise ValueError("Unsubstantiated continuation fact")
            line=lines[-1]
            src=line["evidence_image_id"]
            evidence(i,src,k)
            sources[k]=src
            facts[k]=line["facts"][field]
        known[i]=(dict(facts),dict(sources))
        intents[i]=intents[i-1].update(sites,out,facts,set())
    for row in changes+pauses:
        n=row["step"]
        site=row["site"]
        cmd,target,urgent=command(n)
        facts,pics=known[n]
        if (cmd!="move" or target!=site or not site.startswith("D") or now(n)>row["t"]
                or site in facts or facts.get(shell(site)) is not True or not intents[n-1].on_owed
                or not intents[n].on_owed or intents[n-1].order!=intents[n].order
                or calls[n-1]["output"].get("report")):
            raise ValueError("Unverified conditional handoff")
        pending=tuple(x for x in intents[n].order if x not in facts)
        if row["event"]=="postponed":
            f=photo(row["exposure"],pending[0])
            if (urgent is not False or opt.get("disable_sweep_deferral")
                    or not issued(n)<=f["camera_begin"]<=f["received"]<now(n)):
                raise ValueError("Deferral without prior evidence")
        else:
            if (not opt.get("resume_paused_sweep") or urgent!=row["urgent"]
                    or row["source"]!=pics[shell(site)] or tuple(row["group"])!=pending):
                raise ValueError("Paused a different requirement")
            for k,pic in zip(pending,row["carried"]):
                f=photo(pic,k)
                if not issued(n)<=f["camera_begin"]<=f["received"]<row["t"]:
                    raise ValueError("Unverified retained front")
                if k in row["reserved"]:
                    backup=photo(row["reserved"][k],k)
                    if not f["received"]<backup["camera_begin"]<=backup["received"]<row["t"]:
                        raise ValueError("Not a separate spare")
            physical=[(kind,k) for a,b,kind,k in body if a>=now(n) and
                      not k.startswith("via-")]
            if (physical and physical[0]!=("move",site)) or (not physical and strict):
                raise ValueError("Priority move was displaced")
    accepted={}
    for row in joins:
        i=row["step"]
        n=i-2
        if i not in known and not strict:
            continue
        cut=one("sweep-pause",n)
        earlier=known[n][0]
        facts,pics=known[i-1]
        group=tuple(cut["group"])
        d=cut["site"]
        req=calls[i-2]["input"]
        target=group[0]
        state=State(intents[i-1].order,facts,target,0.,row["remaining"],row["slots"],3,
                    row["motion"],verified_finish=intents[i-1].on_finish,
                    local_detail=local_grant(opt,intents[i-1]))
        active=sum(b-a for a,b,kind,_ in body if kind=="move" and b<=row["t"])
        reached=[k for a,b,kind,k in body if kind=="move" and now(i-1)<=a<=b<=row["t"]]
        if (n!=row["turn"] or row["site"]!=d or group!=tuple(row["group"])
                or list(cut["carried"])!=list(row["carried"]) or row["source"]!=cut["source"]
                or row["detail"]!=req["current_image_id"] or pics.get(d)!=row["detail"]
                or req["geometry"]["station"]!=d or not facts.get(d) or facts!={**earlier,d:facts[d]}
                or intents[n]!=intents[i-1] or command(i-1)!=("move",target,False)
                or calls[i-2]["output"].get("report") or not reached or reached[-1]!=target
                or not now(i-1)<=row["t"]<issued(i) or row["slots"]!=limit-(i-1)
                or not all(isfinite(row[v]) for v in ("motion","remaining"))
                or row["motion"]>motion-active+.002 or row["remaining"]>deadline-row["t"]+.04):
            raise ValueError("Unverified intervening request or arrival")
        proof=one("survey-choice",i)
        tables=[v for v in catalogue(state,opt) if v["packets"]==[list(group)]
                and (v["ok"] or opt.get("reprice_paused"))]
        if opt.get("reprice_paused") and len(tables)==1:
            # Recount directly from exposed stations rather than the live
            # planner's incremental charges.
            full=tables[0]
            have=group[:len(row["carried"])]
            reserved=set(cut["reserved"])
            if (not reserved.issubset(have) or len(have)>1 and set(have)!=reserved
                    or len(set(cut["reserved"].values()))!=len(reserved)):
                raise ValueError("Missing or repeated backup")
            legs=sum(k not in have for k in group[1:])
            photos=sum(k not in have for k in group)+sum(k not in reserved for k in group[:-1])
            initial=legs*opt["move_bound"]+photos*(opt["photo_bound"]+opt["check_bound"])
            front=initial+sum(full["stage_s"])
            cost=front+full["tail"]["seconds"]
            travel=legs*opt["move_bound"]+full["tail"]["motion"]
            if state.remaining<=cost or state.motion_left<=travel or state.sends<full["sends"]:
                raise ValueError("No capacity after prioritizing the close-up")
            tables=[dict(full,ok=True,why="covered",initial_s=initial,first_bound=front,seconds=cost,
                         motion=travel,carried=len(have),reserved=sorted(reserved),new_shutters=photos)]
        if (len(tables)!=1 or proof["why"]!="resume-released-group" or proof["proof"]!=tables[0]
                or proof["selected"]!="combine" or proof["compute_s"]>opt["compute_ms"]/1000.
                or proof["t"]<row["t"] or proof["t"]>=issued(i)):
            raise ValueError("Missing full post-return budget")
        request=calls[i-1]["input"]
        rows=request.get("pending_surveys",[])
        if tuple(x["station"] for x in rows)!=group or len(row["carried"])>=len(group):
            raise ValueError("Wrong resumed block")
        attached=[evidence(i,f["image_id"],f["station"]) for f in rows]
        count=len(row["carried"])
        if (attached[:count]!=list(row["carried"]) or len(set(attached))!=len(group)
                or any(frames[x]["camera_begin"]<row["t"] for x in attached[count:])
                or any(frames[x]["received"]>=frames[y]["camera_begin"] for x,y in zip(attached,attached[1:]))
                or request["geometry"]["station"]!=group[-1]
                or rows[-1]["image_id"]!=request["current_image_id"]):
            raise ValueError("Changed photos in resumed block")
        accepted[i]=count
    return accepted
