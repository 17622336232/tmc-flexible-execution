"""Post-seal adversarial checks of a mobile referee and causal evidence chains.

Never edit an experiment directory. The negative controls mutate independent
temporary copies. They make no transport calls and are never added to the
mission sample or used by the controller.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
from research.flexed_v8.mobile_referee import score
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import audit,BASE,clock_data


def put(path,content):
    path.write_text(json.dumps(content,ensure_ascii=False,allow_nan=False))


def put_rows(path,rows):
    path.write_text("".join(json.dumps(v,ensure_ascii=False,allow_nan=False)+"\n" for v in rows))


def perturb(tmp,change):
    record=tmp/"result.json"
    result=read(record)
    delivered=result["report"]["records"]
    asset=next(v for v in delivered if "asset_id" in v["facts"])
    front=next(v for v in delivered if v["object_id"]==asset["object_id"] and "cracked" in v["facts"])
    second=next(v for v in delivered if v["object_id"]!=front["object_id"] and "cracked" in v["facts"])
    if change=="cross-third-source":
        # The values can even agree, but their two photo identities cannot
        # be interchanged. Tamper both the report and the response copy.
        records=tmp/"private/robot/model_calls.jsonl"
        rows=lines(records)
        q=next(row for row in rows if len(row["input"].get("pending_surveys",[]))==3)
        a,_,b=q["input"]["pending_surveys"]
        flip={a["image_id"]:b["image_id"],b["image_id"]:a["image_id"]}
        for v in [delivered]+[(row.get("output") or {}).get("records",[]) for row in rows]:
            for item in v:
                k=item.get("evidence_image_id")
                if k in flip:
                    item["evidence_image_id"]=flip[k]
        put_rows(records,rows)
    elif change=="omit-cabinet":
        delivered.remove(second)
    elif change=="empty-accepted":
        result["report"]["records"]=[]
    elif change=="use-far-number":
        asset["evidence_image_id"]=front["evidence_image_id"]
    elif change=="wrong-asset":
        # Keep the submitted record and archived observation in agreement
        # about the wrong value. Ground truth is checked only after sealing.
        src=tmp/"private/robot/model_calls.jsonl"
        rows=lines(src)
        for v in rows:
            response=v.get("output") or {}
            for obj in (response,response.get("report") or {}):
                for row in obj.get("records",[]):
                    if row["object_id"]==asset["object_id"] and row.get("facts",{}).get("asset_id"):
                        row["facts"]["asset_id"]="EQ-99"
        asset["facts"]["asset_id"]="EQ-99"
        put_rows(src,rows)
    elif change=="return-heading":
        result["terminal"]["yaw"]+=.4
    elif change=="invalid-surface":
        p=tmp/"masks.json"
        masks=read(p)
        masks[front["evidence_image_id"]]["valid"]=False
        put(p,masks)
    elif change=="stale-camera":
        p=tmp/"private/robot"/(front["evidence_image_id"]+".json")
        meta=read(p)
        meta["epoch"]="other-scene"
        put(p,meta)
    elif change=="tampered-rgb":
        p=tmp/"private/robot"/(front["evidence_image_id"]+".jpg")
        # Change metadata bytes in the *copy*, without modifying any source.
        p.write_bytes(p.read_bytes()+b"wrong digest")
    elif change=="early-approach":
        p=tmp/"private/flight/flight.jsonl"
        rows=lines(p)
        start=next(r for r in rows if r["event"]=="move_start" and r["key"]=="D"+asset["object_id"][1:])
        confirmed=read(tmp/"grade.json")["evidence"][asset["object_id"]]["returned"]
        start["t"]=confirmed-.01
        put_rows(p,rows)
    elif change=="early-home":
        p=tmp/"private/flight/flight.jsonl"
        rows=lines(p)
        start=next(r for r in rows if r["event"]=="move_start" and (r["key"]=="H" or r["key"].startswith("home-leg-")))
        start["t"]=max(e["returned"] for e in read(tmp/"grade.json")["evidence"].values())-.01
        put_rows(p,rows)
    elif change=="unaccounted-send":
        p=tmp/"private/robot/sends.jsonl"
        put_rows(p,lines(p)[:-1])
    else:
        raise ValueError("Unknown control")
    put(record,result)


def controls(ep,cfg):
    outcomes={}
    expected={"omit-cabinet":"missing:","empty-accepted":"missing:","use-far-number":"unsupported:",
              "wrong-asset":"wrong:","return-heading":"return","invalid-surface":"unsupported:",
              "stale-camera":"camera-binding:","tampered-rgb":"camera-binding:","early-approach":"permission-approach:",
              "early-home":"unsupported:","unaccounted-send":"attempt-ledger"}
    if any(len(v["input"].get("pending_surveys",[]))==3 and
           all(got["image_id"] in {item["source"] for item in read(ep/"grade.json")["evidence"].values()}
               for got in v["input"]["pending_surveys"]) for v in lines(ep/"private/robot/model_calls.jsonl")):
        expected["cross-third-source"]="unsupported:"
    with TemporaryDirectory(prefix="flexed-referee-check-") as room:
        for i,change in enumerate(expected):
            sandbox=Path(room)/str(i)
            shutil.copytree(ep/"private",sandbox/"private")
            (sandbox/"simulation/private").mkdir(parents=True)
            shutil.copy2(ep/"simulation/private/truth.json",sandbox/"simulation/private/truth.json")
            for f in ("result.json","masks.json","grade.json"):
                shutil.copy2(ep/f,sandbox/f)
            if not score(sandbox,cfg)["strict"]:
                raise ValueError("Unchanged copy did not pass")
            perturb(sandbox,change)
            g=score(sandbox,cfg)
            if g["strict"] or not any(reason.startswith(expected[change]) for reason in g["failures"]):
                raise AssertionError((change,g["failures"]))
            outcomes[change]=g["failures"]
    return outcomes


def evidence(ep,g):
    """Identify shipped co-reads and actual actions repeated during them."""
    root=ep/"private/robot"
    logs=lines(ep/"private/flight/flight.jsonl")
    calls=lines(root/"model_calls.jsonl")
    events=lines(root/"scheduler.jsonl")
    groups=[]
    for i,r in enumerate(calls,1):
        items={k:v for k,v in g["evidence"].items() if v["call"]==i}
        pictures={v["source"] for v in items.values()}
        if len(pictures)<2:
            continue
        prior={key for v in events if v["event"]=="receipt" and v["call"]<i for key in v["accepted"]}
        new_items={k for k in items if k not in prior}
        new_sources={items[k]["source"] for k in new_items}
        dispatch=r["dispatched_monotonic_seconds"]
        received=r["return_monotonic_seconds"]
        start=next((v for v in events if v["event"]=="advance" and v["step"]==i),None)
        duplicate=[]
        for v in logs:
            if not (dispatch<v["t"]<received and v["event"]=="camera_end" and v["key"] in items):
                continue
            if v["name"]!=items[v["key"]]["exposure"]:
                duplicate.append(v["key"])
        groups.append(dict(step=i,distinct_sources=len(pictures),roles=sorted(k[0] for k in items),
                 new_items=len(new_items),new_sources=len(new_sources),
                 advances_already_shown=bool(start and start["site"] in items),duplicate=duplicate,
                 service=received-dispatch))
    return groups


def materials(ep,g):
    """Count eligible *attempts* before inspecting their returned outcomes.

    A previous, immutable and unjudged attachment can replace a later visit
    only after its actual answer. No scene labels or grading results decide
    membership. A second pass describes what happened to that material.
    """
    folder=ep/"private/robot"
    journal=lines(folder/"scheduler.jsonl")
    flight=lines(ep/"private/flight/flight.jsonl")
    origin=flight[0]
    advanced={r["step"]:r for r in journal if r["event"]=="advance"}
    receipts={r["call"]:r for r in journal if r["event"]=="receipt"}
    joint=[]
    debts=[]
    known=set()
    owed=set()
    for i,r in enumerate(lines(folder/"model_calls.jsonl"),1):
        data=r["input"]
        current=data.get("geometry",{}).get("station")
        now=r["dispatched_monotonic_seconds"]
        ids=[v["image_id"] for v in data.get("recent_images",())]
        offered={}
        if current and current.startswith("D") and current in owed:
            for label,h in zip(ids,r["image_sha256"][:-1]):
                meta=read(folder/(label+".json"))
                k=meta["key"]
                raw=meta["exposure"]
                if k in known or not k.startswith("S") or k not in origin["goals"]:
                    continue
                if (not 0<=(meta["received"])<=now or meta["epoch"]!=origin["epoch"]
                        or digest(folder/(label+".jpg"))!=meta["sha256"] or meta["sha256"]!=h or
                        not any(e["event"]=="camera_end" and e["name"]==raw and e["t"]<=now
                                and e["key"]==k and e["sha256"]==h for e in flight)):
                    raise ValueError("Unbound historical view")
                offered[k]=label
        # Outcomes from this point cannot change the opportunity set above.
        response=r.get("output") or {}
        seen=set(receipts.get(i,{}).get("accepted",[]))
        action=response.get("action") or {}
        leg=advanced.get(i,{})
        destination=action.get("goal")
        if (leg and isinstance(destination,str) and destination in owed-seen
                and leg["site"].startswith("S") and leg["site"] not in known|seen):
            debts.append(dict(call=i,from_site=current,held=leg["site"],old_goal=destination,
                       prior_owed=sorted(owed),accepted=sorted(seen),origin_of_debt="earlier reply"))
        for k,pic in offered.items():
            source=g["evidence"].get(k,{})
            repeated=[v for v in flight if v["t"]>=now and v["event"]=="camera_end" and v["key"]==k]
            joint.append(dict(call=i,side=k,primary=current,adopted=source.get("source")==pic,
                       offered_both=k in seen and current in seen,advance=leg.get("site")==k,
                       later_exposures=len(repeated),
                       repeat_used=bool(repeated and any(v["name"]==source.get("exposure") for v in repeated)),
                       response_s=r["return_monotonic_seconds"]-now))
        known.update(seen)
        owed={token for token in receipts.get(i,{}).get("remaining",[]) if token.startswith("D")}
    return dict(held_new_shells=joint,old_detail_interruptions=debts)


def verify_survey_transfers(log,timings,body,g,receipts,calls):
    """A transfer is not a photograph. Credit only after end-to-end delivery."""
    def keyed(name):
        pairs=[e for e in log if e["event"]=="survey-transfer-"+name]
        ans={e["step"]:e for e in pairs}
        if len(pairs)!=len(ans):
            raise ValueError("Duplicate terminal survey event")
        return ans
    starts=keyed("start")
    picks=keyed("choice")
    keep,restore,cancel=keyed("continued"),keyed("restore"),keyed("cancel")
    if set(keep)&set(restore) or (set(keep)|set(restore)|set(cancel))-starts.keys():
        raise ValueError("Unaccounted terminal survey outcome")
    result=[]
    for i,e in starts.items():
        if i in cancel:
            continue
        pick=picks[i]
        at,via,target=e["at"],e["via"],e["target"]
        t,end=timings[i]
        previous=receipts[i-1]
        label="S"+target[1:]
        releases=[j for j in receipts if j<i and label in receipts[j]["accepted"]
                and any(r.get("object_id")==label and (r.get("facts") or {}).get("cracked") is True
                        for r in (calls[j-1].get("output") or {}).get("records",()))]
        if (not releases or pick["selected"]!="move" or not pick["proof"]["ok"]
                or [k for k in previous["remaining"] if k.startswith("S")]!=[at]
                or target not in previous["remaining"] or target[0]!="D"
                or previous["t"]>t or not t-.002<=pick["t"]<=e["t"]
                or not all(e[k]==pick[k] for k in ("at","via","target"))
                or via!=target and (via not in previous["offer"]
                    or not any(v[2:] == ("photo",via) and v[1]<t for v in body))):
            raise ValueError("Unreleased terminal transfer")
        move=next((v for v in body if v[0]>=e["t"]),None)
        if not move and not g["strict"]:
            continue
        if not move or move[0]<t or move[2:]!=("move",target if via==target else "via-"+via):
            raise ValueError("Unverified terminal travel")
        observed=(calls[i-1].get("output") or {})
        agree=any(row.get("object_id")==at and row.get("evidence_image_id")==calls[i-1]["input"]["current_image_id"]
                  and (row.get("facts") or {}).get("cracked") is False for row in observed.get("records",()))
        if i in keep:
            action=observed.get("action") or {}
            goal=action.get("goal")
            if (not agree or action.get("type")!="move" or
                    (goal!=target and goal!=calls[i-1]["input"]["scene_conditions"]["service_poses"][target])
                    or keep[i]["t"]<receipts[i]["t"]):
                raise ValueError("Incompatible response retained")
        if i in restore and g["strict"]:
            reached=next((a for a in body if a[0]>=restore[i]["t"] and a[3]==at and a[2]=="move"),None)
            if not reached or reached[1]>timings[i+1][0]:
                raise ValueError("Missing reversal")
        proof=g["evidence"].get(at,{})
        destination=g["evidence"].get(target,{})
        delivered=bool(i in keep and g["strict"] and proof.get("call")==i
            and proof["source"]==keep[i]["source"] and destination.get("call",0)>i and
            destination["camera"]>max(end,move[1]) and move[0]<end)
        if delivered and any(v[2]=="photo" and move[0]<v[0]<destination["camera"] for v in body):
            raise ValueError("Extra observation before committed return")
        result.append(dict(step=i,origin=at,via=via,target=target,restored=i in restore,delivered=delivered,
                    overlap_s=max(0.,min(end,move[1])-move[0])))
    return result


def verify_transits(journal,timings,body,g,receipts):
    """Use measured motion only. No exposure or result credited to passage."""
    starts={e["step"]:e for e in journal if e["event"]=="transit-start"}
    choices={e["step"]:e for e in journal if e["event"]=="transit-choice"}
    cancelled={e["step"] for e in journal if e["event"]=="transit-cancelled"}
    resumed={e["step"]:e for e in journal if e["event"]=="transit-continued"}
    reverted={e["step"]:e for e in journal if e["event"]=="transit-restore"}
    result=[]
    for i,start in starts.items():
        if i in cancelled:
            continue
        pick=choices[i]
        at,via,goal=[start[k] for k in ("at","via","target")]
        t,z=timings[i]
        prev=receipts[i-1]
        if (pick["selected"]!="transit" or not pick["proof"]["ok"]
                or prev["t"]>t or pick["t"]<t-.002 or pick["t"]>start["t"]
                or {at,goal}!=set(prev["remaining"]) or not at.startswith("D")
                or not goal.startswith("D") or via not in prev["offer"]
                or not any(q[3]==via and q[2]=="photo" and q[1]<=t for q in body)):
            raise ValueError("Transit without already cleared obligations")
        step=next((q for q in body if q[0]>=start["t"]),None)
        if not step and not g["strict"]:
            continue
        if not step or step[2:]!=("move","via-"+via) or step[0]<t:
            raise ValueError("No physical transfer matching the decision")
        completed=g["evidence"].get(at,{})
        delivered=g["evidence"].get(goal,{})
        transfer=bool(g["strict"] and i in resumed and i not in reverted and completed.get("call")==i
                 and delivered.get("call",0)>i and delivered.get("camera",0)>max(z,step[1])
                 and resumed[i]["target"]==goal and completed["source"]==resumed[i]["source"])
        if transfer and any(q[2]=="photo" and q[0]>=start["t"] and q[0]<delivered["camera"]
                            and q[3]!=goal for q in body):
            raise ValueError("Unexpected intermediate photograph")
        result.append(dict(call=i,at=at,via=via,goal=goal,started_in_wait=step[0]<z,delivered=transfer,
               reverted=i in reverted,overlap_s=max(0.,min(z,step[1])-step[0])))
    return result


def verify_id_legs(journal,timings,body,g,receipts,details,calls):
    """Require the two earlier readings and the new destination's later evidence."""
    def keyed(name):
        events=[x for x in journal if x["event"]==name]
        found={r["step"]:r for r in events}
        if len(found)!=len(events):
            raise ValueError("Duplicate paired flight event")
        return found
    starts=keyed("id-leg-start")
    choices=keyed("id-leg-choice")
    cancelled=keyed("id-leg-cancelled")
    continued=keyed("id-leg-continued")
    rolled=keyed("id-leg-restore")
    paired={q["step"]:q for q in details}
    out=[]
    for step,e in starts.items():
        if step in cancelled:
            continue
        pick=choices[step]
        u,v=timings[step]
        ids=calls[step-1]["input"]["pending_details"]
        goals=[e["first"],e["origin"],e["target"]]
        before=receipts[step-1]
        if (not pick["proof"]["ok"] or pick["selected"]!="travel"
                or len(set(goals))!=3 or set(goals)-set(before["remaining"])
                or not all(k.startswith("D") for k in goals)
                or before["t"]>u or not u<=pick["t"]<=e["t"]
                or goals[:2]!=[item["station"] for item in ids]):
            raise ValueError("Unauthorized or late paired leg")
        visit=next((q for q in body if q[0]>=e["t"]),None)
        if not visit and not g["strict"]:
            continue
        goal=e["target"]
        via=e["via"]
        name=via if via==goal else "via-"+via
        if not visit or visit[2:]!=("move",name) or visit[0]<u:
            raise ValueError("Paired leg differs from actual flight")
        dest=g["evidence"].get(goal,{})
        job=paired[step]
        action=(calls[step-1].get("output") or {}).get("action") or {}
        changed=any(q[2]=="photo" and q[0]>=visit[1] and q[0]<dest.get("camera",0)
                    and q[3]!=goal for q in body)
        ok=bool(g["strict"] and visit[0]<v and step in continued and step not in rolled
                and job["both_delivered"] and dest.get("call",0)>step and not changed
                and dest.get("camera",0)>=max(v,visit[1]) and action.get("type")=="move"
                and action.get("goal")==goal and continued[step]["target"]==goal)
        out.append(dict(step=step,via=via,target=goal,continued=step in continued,delivered=ok,
                        reverted=step in rolled,source_call=dest.get("call"),
                        overlap_s=max(0.,min(visit[1],v)-visit[0])))
    return out


def order_audit(journal,calls,body,receipts,strict,policy=None):
    """Reconstruct each permitted work-order comparison including abstentions."""
    steps=[]
    work={e["call"]:e for e in journal if e["event"]=="work-update"}
    for e in journal:
        if e["event"]!="released-order":
            continue
        step=e["step"]
        reply=calls[step-1]["output"]
        cmd=reply["action"]
        raw=cmd.get("goal")
        if isinstance(raw,dict):
            goals=calls[step-1]["input"]["scene_conditions"]["service_poses"]
            from math import dist
            close=[k for k,v in goals.items() if dist([v[j] for j in "xyz"],[raw[j] for j in "xyz"])<.06
                   and abs(v["yaw"]-raw["yaw"])<.05]
            raw=close[0] if len(close)==1 else None
        receipt=receipts[step]
        many=bool(e.get("expanded"))
        if many and (not (policy or {}).get("many_order") or policy.get("disable_many_order")
                     or not all(work[i].get("many_order") for i in (step-1,step))):
            raise ValueError("Legacy two-item consent does not extend to a larger set")
        if (step<2 or not all(work[i]["on_order"] and work[i]["on_owed"] for i in (step-1,step))
                or work[step]["scope"]!=work[step-1]["scope"] or receipt["t"]>e["t"]
                or cmd.get("type")!="move" or raw!=e["suggested"] or cmd.get("immediate",False) is not False
                or set(receipt["remaining"])!=set(e["due"]) or set(e["sources"])!=set(e["due"])
                or not (3<=len(e["due"])<=6 if many else len(e["due"])==2)
                or raw not in e["due"] or e["selected"] not in e["due"]
                or receipt["conflict"] or receipt["violations"] or reply.get("report")):
            raise ValueError("Order change has no current delegation")
        for site,src in e["sources"].items():
            parent="S"+site[1:]
            if site[0]!="D" or not any(parent in r["accepted"] and src in r["source_ids"] and i<=step and
                    any(row.get("evidence_image_id")==src and row.get("object_id")==parent and
                        (row.get("facts") or {}).get("cracked") is True
                        for row in (calls[i-1].get("output") or {}).get("records",()))
                    for i,r in receipts.items()):
                raise ValueError("Unreleased alternative")
        separate=e["selected"]!=raw
        proof=e.get("proof",{})
        if separate and (not proof.get("ok") or proof["sends"]<len(e["due"])+4
                or proof["order"][0]!=e["selected"] or set(proof["order"])!=set(e["due"])
                or len(proof["order"])!=len(e["due"])):
            raise ValueError("Missing joint completion reserve")
        goal=next((k for a,_,ty,k in body if a>=e["t"] and ty=="move" and not k.startswith("via-")),None)
        if goal!=e["selected"] and (goal or strict):
            raise ValueError("Subsequent physical order differs")
        steps.append(dict(step=step,changed=separate,suggested=raw,selected=e["selected"],
                       why=e["why"],compute_s=e["compute_s"]))
    return steps


def remaining_checks(log,calls,body,receipts,cfg,grade,begin):
    """Only the actual authorized arrival followed by a delivered photo earns credit."""
    from research.flexed_v8.mobile import resolve_station
    from research.flexed_v8.inbound import hops
    opt=cfg["policy"]
    plan={r["step"]:r for r in log if r["event"]=="remaining-order"}
    settled=[v for v in log if v["event"] in ("remaining-order-restored","remaining-order-arrived",
                                             "remaining-order-declined")]
    if (len(plan)!=sum(r["event"]=="remaining-order" for r in log)
            or len(settled)!=len({v["step"] for v in settled})
            or any(v["step"] not in plan for v in settled)):
        raise ValueError("Inconsistent numbered-read decisions")
    work={v["call"]:v for v in log if v["event"]=="work-update"}
    rows=[]
    for i,x in plan.items():
        q=calls[i-1]
        cmd=q["output"]["action"]
        goals=q["input"]["scene_conditions"]["service_poses"]
        r=receipts[i]
        old,new=x["suggested"],x["selected"]
        due=set(x["due"])
        at=x["at"]
        if (not opt.get("revisit_order") or not opt.get("many_order") or opt.get("disable_many_order")
                or i<2 or not all(all(work[z].get(k) for k in ("many_order","on_order","on_owed")) for z in (i-1,i))
                or work[i]["scope"]!=work[i-1]["scope"] or q["output"].get("report")
                or set(cmd)-{"type","goal","immediate"} or cmd["type"]!="move"
                or cmd.get("immediate",False) is not False or resolve_station(cmd["goal"],goals)!=old
                or len(due)!=2 or set(x["releases"])!=due or due!=set(r["remaining"])
                or not {old,new}<=due or at in due or not at.startswith("D") or at not in r["accepted"]
                or r["violations"] or r["conflict"] or q["input"]["geometry"]["station"]!=at
                or x["source"]!=q["input"]["current_image_id"] or x["source"] not in r["source_ids"]
                or not q["return_monotonic_seconds"]<=r["t"]<=x["t"]
                or not any(item.get("evidence_image_id")==x["source"] and item.get("object_id")=="S"+at[1:]
                    and (item.get("facts") or {}).get("asset_id") for item in q["output"].get("records",[]))):
            raise ValueError("No matching detail receipt and instruction")
        for k,src in x["releases"].items():
            parent="S"+k[1:]
            if not k.startswith("D") or not any(j<i and parent in one["accepted"] and src in one["source_ids"]
                   and any(item.get("evidence_image_id")==src and item.get("object_id")==parent
                        and (item.get("facts") or {}).get("cracked") is True
                        for item in calls[j-1]["output"].get("records",[])) for j,one in receipts.items()):
                raise ValueError("Missing earlier release")
        finish=next((e for e in settled if e["step"]==i),None)
        if new==old:
            if finish:
                raise ValueError("Unchanged action cannot claim a switch")
            continue
        proof=x["proof"]
        m,p,s,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
        d=lambda k:abs(int(k[1:])-int(new[1:]))
        first=proof["first_leg"]
        count=max(hops(at,old)+hops(old,new),hops(at,new)+hops(new,old))
        if first!="direct":
            if first not in r["offer"] or d(first)>=d(at):
                raise ValueError("Unverified first waypoint")
            for k in r["offer"]:
                if k==first or d(k)<d(first):
                    count=max(count,1+d(first)-d(k)+hops(k,at)+hops(at,old)+hops(old,new))
        elapsed=sum(u-l for l,u,k,_ in body if u<=x["t"] and k=="move")
        if (not proof["ok"] or first!=x["first_leg"] or not 6<=proof["sends"]<=cfg["per_arm"]-i
                or not count*m+h<=proof["motion"]<cfg["motion_budget"]-elapsed
                or not count*(m+c)+6*(p+s+2*c)+h+2*c<=proof["seconds"]<begin+cfg["deadline"]-x["t"]
                or x["compute_s"]*1000>opt["compute_ms"]):
            raise ValueError("No joint return budget")
        if not finish:
            if grade["strict"]:
                raise ValueError("No settlement")
            continue
        moved=[v for v in body if v[1]>q["dispatched_monotonic_seconds"] and v[0]<finish["t"]]
        changed=finish["event"]=="remaining-order-arrived"
        restored=finish["event"]=="remaining-order-restored"
        if (finish["t"]<x["t"] or any(l<x["t"] or u>finish["t"] or k!="move" for l,u,k,_ in moved)
                or any(not v[3].startswith("via-") or v[3][4:] not in r["offer"] for v in moved[:-1])
                or bool(moved)!=(changed or restored)):
            raise ValueError("Unaccounted intermediate action")
        if moved and (moved[-1][3]!=(new if changed else at)
                     or moved[0][3]!=(new if first=="direct" else "via-"+first)):
            raise ValueError("Wrong actual position after a remaining-order decision")
        proof_image=grade["evidence"].get(new,{})
        camera=next((v for v in body if v[0]>=finish["t"]),None)
        if changed and (finish["site"]!=new or (camera and camera[2:]!=("photo",new))):
            raise ValueError("Wrong photograph after arrival")
        used=bool(changed and grade["strict"] and camera and proof_image.get("camera")==camera[0]
                  and proof_image.get("call",0)>i)
        rows.append(dict(call=i,suggested=old,selected=new,arrived=changed,restored=restored,delivered=used))
    return rows


def paused_evidence(ep,cfg,strict):
    """Only the registered corrected protocol can submit a cross-turn release."""
    from research.flexed_v8.pause_audit import audit as verify
    robot=ep/"private/robot"
    calls=lines(robot/"model_calls.jsonl")
    journal=lines(robot/"scheduler.jsonl")
    if not any(q["event"] in ("sweep-pause","sweep-rejoin") or
        (q["event"]=="postponed" and q.get("reason")=="confirmed-forward-sweep") for q in journal):
        return {}
    def original(directory):
        index={}
        for file in directory.glob("onboard_*.json"):
            value=read(file)
            if not value.get("sha256") or digest(file.with_suffix(".jpg"))!=value["sha256"]:
                raise ValueError("Unverified stored exposure")
            index[file.stem]=value
        return index
    frames=original(ep/"private/flight")
    aliases=original(robot)
    _,body,_=clock_data(ep)
    opt=dict(cfg["policy"])
    if ep.name=="priority-first":
        opt.update(disable_sweep_deferral=True)
    if ep.name=="stationary-first":
        if any(x["event"] in ("advance","advance-followup") and
              any(z["event"]=="sweep-ready" and z["step"]==x["step"] and z["packet"]==0 for z in journal)
              for x in journal):
            raise ValueError("First departure ablation moved during the first packet")
    return verify(journal,calls,frames,aliases,body,opt,limit=cfg["per_arm"],
                  motion=cfg["motion_budget"],deadline=read(ep/"result.json")["started"]+cfg["deadline"],
                  strict=strict)


def timing_and_adoption(ep,cfg,g):
    """Measure the dispatch-to-motion interval, not only the selector call.

    Also link a deferred request to each distinct receipt and original
    delivered exposure. Never count the pre-request action as wait overlap.
    """
    journal=lines(ep/"private/robot/scheduler.jsonl")
    calls=lines(ep/"private/robot/model_calls.jsonl")
    steps,body,_=clock_data(ep)
    timings={i:(a,b) for a,b,_,i in steps}
    receipts={e["call"]:e for e in journal if e["event"]=="receipt"}
    receipts_pending={e["step"]:e for e in journal if e["event"]=="paired-receipt"}
    actions=[e for e in journal if e["event"] in ("advance","advance-followup")]
    positions=[(e["step"],e["site"]) for e in actions]
    if len(positions)!=len(set(positions)):
        raise ValueError("Repeated action credit")
    survey={e["step"]:e for e in journal if e["event"]=="survey-choice"}
    preparations={e["step"]:e for e in journal if e["event"]=="collect-before-send"}
    scores={e["step"]:e for e in journal if e["event"]=="selection"}
    compute=[e["compute_s"] for e in journal if e["event"] in
             ("survey-choice","selection","arrival-choice","transit-choice","detail-choice","return-protection","id-leg-choice","sweep-renew","sweep-reprice","survey-transfer-choice")]
    if abs(sum(compute)-g["compute_s"])>1e-6:
        raise ValueError("Incomplete decision overhead")
    orders=order_audit(journal,calls,body,receipts,g["strict"],cfg["policy"])
    remaining=remaining_checks(journal,calls,body,receipts,cfg,g,read(ep/"result.json")["started"])
    compute.extend(r["compute_s"] for r in orders)
    compute.extend(r["compute_s"] for r in journal if r["event"] in ("remaining-order","remaining-order-check","packet-stage-choice","deferred-leg-choice","attached-scan","return-join-check","landed-order","sweep-pause","sweep-rejoin-denied","detail-route-declined","detail-route-check","common-route-choice"))
    for e in receipts.values():
        if cfg["policy"].get("dispatch_clock") and e.get("feedback_s") is not None:
            a,b=timings[e["call"]]
            if abs(e["feedback_s"]-(b-a))>1e-9 or b>e["t"]:
                raise ValueError("Service feedback precedes the answer or includes setup")
    adopted={g["evidence"][e["key"]]["exposure"] for e in g["adopted"]}
    travel=[]
    for a in actions:
        step=a["step"]
        if step not in timings:
            raise ValueError("Action lacks a corresponding request")
        t,z=timings[step]
        leg=next((p for p in body if p[0]>=a["t"] and p[2]=="move"),None)
        if not leg or leg[3]!=a["site"]:
            if not g["strict"]:
                continue
            raise ValueError("No corresponding physical action")
        start,end,_,key=leg
        if start<t or a["t"]<t-.002:
            raise ValueError("Moved before dispatch")
        shot=next((p for p in body if p[0]>=end and p[2]=="photo" and p[3]==key),None)
        credit=max(0.,min(z,end)-start)
        if shot:
            credit+=max(0.,min(z,shot[1])-shot[0])
        used=any(v["step"]==step and v["key"]==key for v in g["adopted"])
        travel.append(dict(step=step,site=key,launch_ms=(start-t)*1e3,selection_ms=scores[step]["compute_s"]*1e3,
                           real_overlap_s=credit,delivered=used,fully_in_wait=bool(shot and shot[1]<=z)))
    if sum(v["real_overlap_s"] for v in travel)>g["overlap_s"]+.001:
        raise ValueError("Double credited work")
    recovered=(paused_evidence(ep,cfg,g["strict"]) if cfg["policy"].get("strict_sweep_receipt") else {})
    prepared={e["step"]:e for e in journal if e["event"]=="sweep-ready"}
    continued={e["step"]:e for e in journal if e["event"]=="sweep-renew"}
    paired=[]
    for ev in journal:
        if ev["event"]!="paired-input":
            continue
        step=ev["step"]
        began=preparations.get(step)
        picked=survey.get(step)
        staged=prepared.get(step)
        if staged:
            first_step=step-staged["packet"]
            picked=survey[first_step]
            pay=continued[step]
            groups=picked["proof"]["packets"]
            source=receipts[first_step-1]
            if (began or not pay["proof"]["ok"] or not 0<=pay["carried"]<=len(staged["group"])
                    or pay["packet"]!=staged["packet"] or not pay["t"]<=staged["t"]<=ev["t"]
                    or picked["proof"].get("mode") not in ("sweep","variable-fronts")
                    or staged["exposures"]!=ev["exposures"]
                    or [k for k in source["offer"] if k in source["remaining"]]!=[k for pair in groups for k in pair]
                    or set(picked["proof"].get("owed",[]))!={k for k in source["remaining"] if k.startswith("D")}
                    or groups[staged["packet"]]!=staged["group"]):
                raise ValueError("Missing multi-service authority")
        elif not began:
            raise ValueError("Pair lacks preparation")
        if not picked or picked["selected"]!="combine" or not picked["proof"]["ok"]:
            raise ValueError("Pair lacks legal selection")
        if step not in timings and not g["strict"]:
            paired.append(dict(step=step,status="not-dispatched"))
            continue
        q=calls[step-1]
        t,z=timings[step]
        targets=[row["station"] for row in ev["fields"]]
        ids=[row["image_id"] for row in ev["fields"]]
        prev=receipts[step-1]
        if staged:
            release=step-1 if staged["packet"]==0 else step-2
            if (prev["t"]>pay["t"] or prev["offer"]!=source["offer"]
                    or staged["group"]!=targets or staged["source"]!=ids[0]
                    or set(targets)-set(receipts[release]["remaining"])
                    or not any(v["event"]=="work-update" and v["call"]==release
                               and v.get("on_owed") for v in journal)):
                raise ValueError("Invalid pending survey renewal")
        elif (prev["t"]>picked["t"] or picked["t"]>began["t"] or began["t"]>ev["t"]
              or targets!=[began["origin"],began["site"]]):
            raise ValueError("Undocumented collection")
        if (ev["t"]>t or q["input"].get("pending_surveys")!=ev["fields"]
                or len(set(ids))!=len(ids) or len(set(targets))!=len(ids)
                or len(ids) not in (2,3) or (len(ids)==3 and (not staged or picked["proof"].get("mode")!="variable-fronts"))
                or set(targets)-set(prev["remaining"]) or set(targets)-set(prev["offer"])):
            raise ValueError("Undocumented deferred request")
        photos=[read(ep/"private/robot"/(pic+".json")) for pic in ids]
        if staged:
            carry=recovered.get(step,0)
            if (photos[0]["camera_begin"]<timings[step-1-int(bool(carry))][0]
                    or any(x["received"]>=y["camera_begin"] for x,y in zip(photos,photos[1:]))
                    or photos[-1]["received"]>staged["t"]):
                raise ValueError("Reversed staged camera order")
            for j,item in enumerate(photos):
                if step in recovered and pay["carried"]!=max(1,carry):
                    raise ValueError("Different number of recovered observations")
                if j<carry:
                    if (staged["packet"]!=0 or item["received"]>picked["t"] or picked["t"]>pay["t"]
                            or (not j and item["exposure"]!=picked["first"])):
                        raise ValueError("Different rejoined exposure")
                    continue
                if staged["packet"]==0 and j==0:
                    if (pay["carried"]!=1 or item["received"]>picked["t"] or picked["t"]>pay["t"]
                        or item["exposure"]!=picked["first"] or picked["proof"].get("mode")!="variable-fronts"):
                        raise ValueError("Unknown initial exposure")
                    continue
                if j<pay["carried"]:
                    early=[v for v in actions if v["step"]==step-1 and v["site"]==item["key"]]
                    if len(early)!=1 or early[0]["t"]>item["camera_begin"] or item["received"]>pay["t"]:
                        raise ValueError("Unconfirmed collection under a pending receipt")
                elif item["camera_begin"]<prev["t"]:
                    raise ValueError("Unreported early photo")
        elif photos[0]["received"]>picked["t"] or photos[1]["camera_begin"]<began["t"]:
            raise ValueError("Unsupported ordinary collection")
        if (photos[-1]["received"]>t or [m["exposure"] for m in photos]!=ev["exposures"]
                or [m["key"] for m in photos]!=targets or [m["sha256"] for m in photos]!=q["image_sha256"][-len(ids):]
                or [r["image_id"] for r in q["input"]["recent_images"]][1:]+[q["input"]["current_image_id"]]!=ids):
            raise ValueError("Synthetic or chronologically invalid pair")
        accepted=receipts_pending.get(step,{}).get("accepted",[])
        issued=[k for k in targets if k in receipts.get(step,{}).get("accepted",[])]
        if set(issued)!=set(accepted):
            raise ValueError("First-return accounting differs")
        cited=[k for key,k in enumerate(targets) if g["evidence"].get(k,{}).get("source")==ids[key]
               and g["evidence"][k]["call"]==step]
        if any(x not in issued for x in cited):
            raise ValueError("Unreported fact credited")
        paired.append(dict(step=step,fields=targets,answered=issued,in_report=cited,
               both_delivered=len(cited)==len(ids)==2 and g["strict"],all_delivered=len(cited)==len(ids) and g["strict"],seconds=z-t,first_from_advance=photos[0]["exposure"] in adopted,
               second_in_preparation=photos[1]["received"]<=t,exposure_count=len(photos),time_before_send_s=t-(pay["t"] if staged else picked["t"]),
               forecast=None if staged else picked.get("value",{}).get("gain_s"),status=(q.get("error") or {}).get("code","complete")))
    details=[]
    for ev in journal:
        reused=ev["event"]=="attached-scan" and ev.get("why")=="bound"
        if ev["event"]!="detail-input" and not reused:
            continue
        step=ev["step"]
        if reused:
            grant=next(v for v in journal if v["event"]=="work-update" and v["call"]==step-1)
            if (not cfg["policy"].get("bind_attached_pair") or not grant["on_order"] or not grant["on_owed"]
                    or ev["proof"].get("repairs")!=3 or ev["proof"].get("sends")!=5):
                raise ValueError("No support for already held pair")
            fields=ev["pair"]
            pick=dict(ev,selected="combine")
            begin=dict(origin=ev["target"],site=ev["at"],t=ev["t"])
        else:
            fields=ev["fields"]
            pick=next(v for v in journal if v["event"]=="detail-choice" and v["step"]==step)
            begin=next(v for v in journal if v["event"]=="collect-detail-before-send" and v["step"]==step)
        prev=receipts[step-1]
        targets=[r["station"] for r in fields]
        ids=[v["image_id"] for v in fields]
        if (not pick["proof"]["ok"] or pick["selected"]!="combine" or prev["t"]>pick["t"]
                or pick["t"]>begin["t"] or begin["t"]>ev["t"] or set(targets)-set(prev["remaining"])
                or any(k.startswith("S") for k in prev["remaining"])
                or len(set(ids))!=2 or len(set(targets))!=2
                or targets!=[begin["origin"],begin["site"]]):
            raise ValueError("Undocumented or unapproved detail pair")
        if step not in timings and not g["strict"]:
            details.append(dict(step=step,status="not-dispatched"))
            continue
        q=calls[step-1]
        a,b=timings[step]
        if q["input"].get("pending_details")!=fields or ev["t"]>a:
            raise ValueError("Missing detail sources")
        proof=[]
        for site,pic,exposure in zip(targets,ids,ev["exposures"]):
            frame=read(ep/"private/robot"/(pic+".json"))
            positive="S"+site[1:]
            before=[j for j,r in receipts.items() if j<step and positive in r["accepted"] and
                    any(k.get("object_id")==positive and k.get("facts",{}).get("cracked") is True
                        for k in (calls[j-1].get("output") or {}).get("records",[]))]
            if (not before or max(timings[min(before)][1],receipts[min(before)]["t"])>frame["camera_begin"]
                    or frame["key"]!=site or frame["received"]>a or frame["exposure"]!=exposure
                    or frame["sha256"] not in q["image_sha256"]):
                raise ValueError("Close-up before positive release")
            proof.append(frame)
        if (proof[0]["received"]>pick["t"] or (not reused and proof[1]["camera_begin"]<begin["t"]) or
                (reused and (proof[1]["received"]>pick["t"] or proof[0]["received"]>=proof[1]["camera_begin"]
                 or [p["sha256"] for p in proof]!=q["image_sha256"][1:]))):
            raise ValueError("Reordered detail evidence")
        accepted=[k for k in targets if k in receipts.get(step,{}).get("accepted",())]
        cited=[k for k,pic in zip(targets,ids) if g["evidence"].get(k,{}).get("source")==pic
               and g["evidence"][k]["call"]==step]
        if set(cited)-set(accepted):
            raise ValueError("Unsupported paired ID")
        details.append(dict(step=step,fields=targets,answered=accepted,in_report=cited,reused=reused,
                            both_delivered=len(cited)==2 and g["strict"],seconds=b-a))
    from research.flexed_v8.detail_audit import validate as check_detail_route
    decision_paths=check_detail_route(journal,calls,body,cfg["policy"],slots=cfg["per_arm"],
         until=read(ep/"result.json")["started"]+cfg["deadline"],motion=cfg["motion_budget"],strict=g["strict"])
    transits=verify_transits(journal,timings,body,g,receipts)
    credited=sum(q["overlap_s"] for q in transits if q["delivered"])
    id_legs=verify_id_legs(journal,timings,body,g,receipts,details,calls)
    useful=sum(v["overlap_s"] for v in id_legs if v["delivered"])
    last=verify_survey_transfers(journal,timings,body,g,receipts,calls)
    cover=sum(v["overlap_s"] for v in last if v["delivered"])
    from research.flexed_v8.packet_audit import verify,verify_intervening
    inserted=verify_intervening(journal,timings,body,g,receipts,calls,cfg["policy"])
    new=verify(journal,timings,body,g,receipts,calls,cfg["policy"])
    packet=sum(v["overlap_s"] for v in new if v["delivered"])
    from scripts.flexed_v8_shared_route import validate
    shared=validate(journal,timings,body,cfg,g,receipts,calls,read(ep/"result.json")["started"])
    common=sum(v["overlap_s"] for v in shared if v["delivered"])
    if common+packet+cover+credited+useful+sum(v["real_overlap_s"] for v in travel)>g["overlap_s"]+.001:
        raise ValueError("Credited two actions during a single segment")
    return dict(advances=travel,combined=paired,detail_pairs=details,detail_paths=decision_paths,transits=transits,transit_overlap_s=credited,
                order_checks=orders,remaining_checks=remaining,intervening=inserted,packet_paths=new,adopted_packet_overlap_s=packet,
                id_legs=id_legs,adopted_id_leg_overlap_s=useful,
                common_routes=shared,adopted_common_s=common,
                survey_transfers=last,adopted_survey_transfer_s=cover,
                permissions=sum(q.get("on_owed",False) for q in journal if q["event"]=="work-update"),
                arrival_reviews=sum(q["event"]=="arrival-choice" for q in journal),
                usable_overlaps=sum(q["real_overlap_s"] for q in travel if q["delivered"] and g["strict"]),
                decision_ms=[t*1000 for t in compute],overruns=sum(1000*t>cfg["policy"]["compute_ms"] for t in compute),
                setup_s=sum(sum(q.get("preparation_seconds",{}).values()) for q in calls))


def inspect(groups,*,all_passed=False):
    rows=[]
    for group in groups:
        path=BASE/group
        cfg=read(path/"registration.json")["config"]
        for name in cfg["order"]:
            ep=path/name
            if not ep.is_dir():
                continue
            audit(ep,cfg)
            g=read(ep/"grade.json")
            result=dict(group=group,arm=name,passed=g["strict"],co_reads=evidence(ep,g),timings=timing_and_adoption(ep,cfg,g),**materials(ep,g))
            if g["strict"] and (all_passed or name=="flexed" or any(v.get("exposure_count")==3 for v in result["timings"]["combined"])):
                result["challenges"]=controls(ep,cfg)
                audit(ep,cfg)
            rows.append(result)
    return rows


def main():
    ap=ArgumentParser()
    ap.add_argument("groups",nargs="+")
    ap.add_argument("--all-passed",action="store_true",help="Challenge every strictly completed arm, including reference methods")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    result=inspect(args.groups,all_passed=args.all_passed)
    write(args.out,dict(scope="Post-seal checks only. No new robot executions, no new sends.",
                         rows=result,program=digest(Path(__file__))))
    print("Copies rejected",sum(len(r.get("challenges",{})) for r in result))
    for r in result:
        if r["co_reads"] or r["held_new_shells"] or r["old_detail_interruptions"]:
            print(r["group"],r["arm"],r["co_reads"],r["held_new_shells"],r["old_detail_interruptions"])


if __name__=="__main__":
    main()
