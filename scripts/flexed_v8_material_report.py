"""Verify V8 departures and their actual contribution on all four registered layouts."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_execution_roles import measure,breakdown,COSTS
from scripts.flexed_v8_generalization import code_id,config,ARM
from scripts.flexed_v8_material_protocol import (GROUPS,RELATION_GROUPS,STRUCTURED_GROUPS,SHARED_GROUPS,
                                                CONTINUATIONS,EXECUTED_SHARED,RECEIPT_GROUPS,FORECAST_GROUPS,RELEASE_GROUPS,
                                                TRANSFER_GROUPS,files)
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,check_csv
from scripts.flexed_v8_paired_report import literal_plan

PROTOCOL="9a29a9b6c4d63fd7bfefffc4e740a609d2b5bc7e770a61d436530e6b4c62a30b"
PUBLIC=Path("docs/FLEXED_V8_MATERIAL_METRICS.csv")
RELATION_PROTOCOL="0620a9c0782c976c62bac8837bad58cfa623744b8eb8ba9f6dba01551c930222"
RELATION_PUBLIC=Path("docs/FLEXED_V8_RELATION_METRICS.csv")
TYPED_PROTOCOL="f09a2034ed766a36b2e7c97d15056742fc37f2c301d4c35b9208e41023cf8aa7"
TYPED_PUBLIC=Path("docs/FLEXED_V8_TYPED_METRICS.csv")
SHARED_PROTOCOL="a3057b2fbbcef8c5d9441e24ebb819af639a7b18e398e23e7289bf28832580ed"
SHARED_PUBLIC=Path("docs/FLEXED_V8_SHARED_METRICS.csv")
GUARDED_PROTOCOL="18260f021dc6fbe4f9c1ae827c6afba47a679d3e547b8aab9538fe1f5b8a0b0f"


RECEIPT_PROTOCOL="50aa9e05118fda59f9bad8f0c577c61c58a8dd493f3ed30b4c07c86059321ac9"
RECEIPT_PUBLIC=Path("docs/FLEXED_V8_RECEIPT_METRICS.csv")
FORECAST_PROTOCOL="b1576fa41c9f15323f265ef97cf1f54c5413b962115b483be085cfc0c2787503"
FORECAST_PUBLIC=Path("docs/FLEXED_V8_FORECAST_METRICS.csv")
RELEASE_PROTOCOL="1ffff5699e7b615ff5d5fb518afc7ef26886975ec9c18d3059d47b19bd553771"
RELEASE_PUBLIC=Path("docs/FLEXED_V8_RELEASE_METRICS.csv")
TRANSFER_PROTOCOL="4b2014ad54b923b625d68882a5c7d3308b38e675fe9a0cc1f647cd210d2b0edf"
TRANSFER_PUBLIC=Path("docs/FLEXED_V8_MIXED_METRICS.csv")


def verify_protocol(groups,protocol):
    if groups==EXECUTED_SHARED:
        if protocol!=GUARDED_PROTOCOL:
            raise ValueError("Missing stage-specific registration")
        verify_protocol(SHARED_GROUPS,SHARED_PROTOCOL)
        verify_protocol(tuple(CONTINUATIONS),GUARDED_PROTOCOL)
        for n,(old,_) in CONTINUATIONS.items():
            lhs,rhs=[read(BASE/config(j)["id"]/"registration.json") for j in (old,n)]
            if any(lhs[k]!=rhs[k] for k in ("world","settings","goals")):
                raise ValueError("World or hardware changed during the pre-launch correction")
            if dict(lhs["config"],id=rhs["config"]["id"],amends=config(n)["amends"])!=rhs["config"]:
                raise ValueError("Changed prospective task")
        return
    manifests=[read(BASE/config(n)["id"]/"registration.json") for n in groups]
    if code_id(manifests)!=protocol or len(set(m["world"] for m in manifests))!=len(groups):
        raise ValueError("Unmatched code or world")
    for n,m in zip(groups,manifests):
        if m["config"]!=config(n):
            raise ValueError("Changed contract")
        files(m["config"],m)


def possibilities_at(cfg,events,request,event,selection=None):
    """Classify work from the visible prefix only, before reading any result.

    Known-next work can be covered by an ordinary asynchronous controller.
    An item is not genuinely optional merely because it has a new ID.
    """
    from research.flexed_v8.mobile import Ledger
    from research.flexed_v8.dual_sensor import PairLedger
    from research.flexed_v8.paired_choice import Plan
    from scripts.flexed_v8_row import public_controls
    grant=next(e for e in events if e["event"]=="pair-delegation" and e["accepted"] and e["t"]<event["t"])
    schema=public_controls(cfg)["inspection"]
    dual=getattr(schema,"pair_sources",False)
    cls=PairLedger if dual else Ledger
    ledger=cls(tuple("S%d"%i for i in range(1,5)),"prefix",schema=schema)
    data=request["input"]
    for row in data.get("records",[]):
        fields=schema.fields(row,ledger.sites)
        if len(fields)!=1:
            raise ValueError("Unmeasured prefix field")
        k,value=fields[0]
        if k in ledger.rows:
            raise ValueError("Ambiguous visible prefix")
        ledger.rows[k]=row
    asked=tuple(q["view"] for q in data["question_photos"])
    results=set()
    # Use both conservatively when a historical log did not record a
    # follow-up batching preference. Require the actual request to match.
    state=(selection or {}).get("incumbent")
    if cfg.get("typed_guards") and not state:
        raise ValueError("Missing incumbent before departure")
    if state:
        if (state["visible"]!=ledger.facts or sorted(state["group"])!=sorted(asked)
                or state["order"]!=grant["order"] or sorted(state["follow"])!=sorted(grant["follow"])):
            raise ValueError("Candidate changed the visible prefix")
        # Camera attachment order can be preserved when the itinerary
        # changes. Use the actual collection group for physical succession.
        grant=state
        asked=tuple(state["group"])
    for combine in ((state["combine"],) if state else (False,True)):
        plan=Plan(tuple(grant["order"]),tuple(grant["follow"]),bool(grant["batch"]),combine,
                  True,True,True,getattr(schema,"single_target",False),(),"prefix",ledger.collective,not dual)
        if state and (state.get("priority") or state.get("immediate_follow")):
            from dataclasses import replace
            plan=replace(plan,priority=state.get("priority",""),immediate_follow=state.get("immediate_follow",""))
        for delayed in ((state["delayed"],) if state else (False,True)):
            if plan.next(ledger.facts,delayed)!=asked:
                continue
            for bits in plan.active_bits(ledger.facts):
                rest=plan.route(ledger.facts,bits,delayed)[1:]
                immediate=bool(rest and rest[0][0]==event["site"])
                required=any(event["site"] in part for part in rest)
                results.add((immediate,required))
    if not results:
        return "unclassified"
    if all(first for first,_ in results):
        return "known"
    if all(needed for _,needed in results):
        return "reordered"
    return "optional"


def departure_evidence(events,grade,calls,jobs,body,cfg):
    """One service may support two body legs, not two independent savings."""
    receipts={(r["step"],r["key"]):r for r in grade["adopted"]}
    if len(receipts)!=len(grade["adopted"]):
        raise ValueError("An exposure was credited twice")
    pending={}
    issued={}
    detail=[]
    overlap=0.
    unlinked=0.
    legs=Counter()
    for event in events:
        key=event.get("step"),event.get("site")
        step=key[0]
        if event["event"]=="selection" and event.get("stage") in ("pending","after-shutter"):
            pending[step]=event
        if event["event"]!="advance":
            continue
        q=pending.get(step,{})
        name=event["selected"]
        score=q.get("scores",{}).get(name,{})
        if (key in issued or not q.get("proof",{}).get("ok") or not score.get("accepted")
                or q["selected"]!=name or q["target"]!=key[1] or q["t"]>event["t"]
                or q["compute_s"]>cfg["policy"]["compute_ms"]*.001 or score["risk_delta"]>0
                or score["gain_s"]<=cfg["policy"]["margin"] or q["blocks"]<cfg["policy"]["min_rows"]):
            raise ValueError("No contemporaneous justified departure")
        sent,end,_,_=jobs[step-1]
        action=next((a for a in body if a[0]>=event["t"] and a[2]=="move"),None)
        if not action or action[3]!=key[1] or not sent<=event["t"]<=action[0]<end:
            raise ValueError("Motion did not begin on the outstanding job")
        if q["stage"]=="after-shutter":
            before=(step,event["origin"])
            source=next((v for v in events if v["event"]=="advance-photo" and
                           (v["step"],v["site"])==before and v["received"]<=q["t"]),None)
            if not source or before not in issued or event["origin"] not in q["preserved"]:
                raise ValueError("No previous shutter at second departure")
        issued[key]=name
        kind=name[0]
        effect=possibilities_at(cfg,events,calls[step-1],event,q)
        legs[effect]+=1
        legs[kind]+=1
        legs["second"]+=int(q["stage"]=="after-shutter")
        legs["later"]+=int(q["delayed"])
        used=receipts.get(key)
        if used:
            proof=grade["evidence"][key[1]]
            later=calls[proof["call"]-1]
            photo=next((a for a in body if a[0]==proof["camera"] and a[2]=="photo"),None)
            if (not photo or photo[3]!=key[1] or proof["call"]<=step
                    or proof["source"]!=used["source"] or proof["source"] not in shown_ids(later["input"])
                    or (photo[1]<=end)!=used["exposure_before_return"]):
                raise ValueError("No later bound judgment")
            overlap+=sum(max(0.,min(b,end)-max(a,sent)) for a,b,*_ in (action,photo))
            legs["credited_"+kind]+=1
            legs["credited_"+effect]+=1
        else:
            unlinked+=action[1]-action[0]
        detail.append(str(step)+"-"+kind+"-"+("used" if used else "uncredited"))
    if not set(receipts)<=set(issued) or overlap>grade["overlap_s"]+.0001:
        raise ValueError("Excess credit")
    return dict(local_legs=legs["P"],next_legs=legs["G"],second_legs=legs["second"],
                local_adopted=legs["credited_P"],next_adopted=legs["credited_G"],
                known_next=legs["known"],reordered_due=legs["reordered"],optional_legs=legs["optional"],
                unclassified=legs["unclassified"],optional_adopted=legs["credited_optional"],
                delayed_legs=legs["later"],evidenced_overlap_s=round(overlap,6),
                uncredited_motion_s=round(unlinked,6),commitments=" ".join(detail))


def submission_gate(n,method="flexed"):
    """Keep submission, time overlap and eventual contribution separate."""
    cfg=config(n)
    base=BASE/cfg["id"]/method
    grade=read(base/"grade.json")
    events=lines(base/"private/robot/scheduler.jsonl")
    calls=lines(base/"private/robot/model_calls.jsonl")
    body=clock_data(base)[1]
    after=before=absent=0
    used_after=0
    overlap=adopted=0.
    credits={(v["step"],v["key"]) for v in grade["adopted"]}
    for event in events:
        if event["event"]!="advance":
            continue
        step,site=event["step"],event["site"]
        call=calls[step-1]
        rel=call.get("connection_phase_seconds",{}).get("submitted")
        planned=call["dispatched_monotonic_seconds"]
        finish=call["return_monotonic_seconds"]
        leg=next((a for a in body if a[0]>=event["t"] and a[2]=="move"),None)
        if not leg or leg[3]!=site or not planned<=event["t"]<=leg[0]<finish:
            raise ValueError("No physical commitment in the service interval")
        if rel is None:
            absent+=1
            continue
        submitted=planned+rel
        if not planned<=submitted<=finish:
            raise ValueError("Invalid submission time")
        if event["t"]>=submitted:
            after+=1
            used_after+=int((step,site) in credits)
        else:
            before+=1
        if cfg.get("typed_guards") and (event.get("local_write") is None or
                abs(submitted-event["local_write"])>1e-5):
            raise ValueError("Missing emission event at decision")
        segments=[leg]
        if (step,site) in credits:
            p=grade["evidence"][site]["camera"]
            shot=next(a for a in body if a[0]==p and a[2]=="photo" and a[3]==site)
            segments.append(shot)
        dt=sum(max(0.,min(finish,b)-max(submitted,a)) for a,b,*_ in segments)
        overlap+=dt
        if (step,site) in credits:
            adopted+=dt
    if cfg.get("typed_guards") and (before or absent):
        raise ValueError("Advance before local write")
    if adopted>overlap or overlap>grade["overlap_s"]+.0001:
        raise ValueError("Extra overlap attributed to released work")
    return dict(pre_write=before,no_write=absent,post_write=after,post_write_adopted=used_after,
                verified_after_write_s=round(adopted,6))


def choices(n):
    """Export public relative clocks only. Never publish replies, pixels or identifiers."""
    cfg=config(n)
    root=BASE/cfg["id"]/"flexed"
    grade=read(root/"grade.json")
    timeline=lines(root/"private/robot/scheduler.jsonl")
    adopted={(e["step"],e["key"]):e for e in grade["adopted"]}
    calls=lines(root/"private/robot/model_calls.jsonl")
    jobs,body,_=clock_data(root)
    issued=0
    for i,event in enumerate(timeline):
        if event["event"]!="selection" or event.get("stage") not in ("pending","after-shutter"):
            continue
        step=event["step"]
        at,end,*_=jobs[step-1]
        upload=calls[step-1].get("connection_phase_seconds",{}).get("submitted")
        if upload is None or abs(event["setup_s"]-upload)>.00001:
            raise ValueError("Service timestamp mismatch")
        selected=event["selected"]
        move=None
        for item in timeline[i+1:]:
            if item["event"]=="selection" or item.get("step",step)!=step:
                break
            if item["event"]=="advance":
                move=item
                break
        proof=event["checks"]
        scores=event["scores"]
        first=event["incumbent"]["delayed"]
        offer=event["alternatives"]
        row=dict(group=cfg["id"],step=step,when=event["stage"],age_origin=event.get("age_from",""),
                 lag_s=round(event["elapsed"],6),from_site=event["at"],legal_instrument=" ".join(offer),
                 joint_feasible=" ".join(k for k in offer if proof.get(k,{}).get("ok")),
                 priced=" ".join(k for k in offer if "gain_s" in scores.get(k,{})),
                 history_layouts=event.get("blocks",0),decision=selected,cause=event["why"],
                 cost_ms=round(1000*event["compute_s"],6),dispatched=bool(move),
                 task_pass=grade["strict"],prior_defer=first,applied_defer=event["delayed"] if move else first,
                 expected_gain_s="",risk_delta="",movement_after_write_s="",lead_at_departure_s="",
                 destination="",class_at_issue="",used=False,strict_use=False,shutter_before_reply="",
                 capture_lead_s="",reading_lag_s="")
        if move:
            if selected=="W" or selected!=move["selected"]:
                raise ValueError("Move not selected")
            issued+=1
            k=move["site"]
            action=next(s for s in body if s[2]=="move" and s[0]>=move["t"])
            used=adopted.get((step,k))
            if not at+upload<=move["t"]<=action[0]<end or action[-1]!=k:
                raise ValueError("Missing causal motion boundary")
            row.update(expected_gain_s=round(scores[selected]["gain_s"],6),
                       risk_delta=round(scores[selected]["risk_delta"],6),
                       movement_after_write_s=round(action[0]-at-upload,6),
                       lead_at_departure_s=round(end-action[0],6),destination=k,
                       class_at_issue=possibilities_at(cfg,timeline,calls[step-1],move,event),
                       used=bool(used),strict_use=bool(used and grade["strict"]))
            if used:
                source=grade["evidence"][k]
                shutter=next(s for s in body if s[2]=="photo" and s[0]==source["camera"])
                reader=jobs[source["call"]-1]
                lag=reader[0]-end
                if (lag<0 or shutter[1]>reader[0] or source["source"]!=used["source"] or
                        used["exposure_before_return"]!=(end>=shutter[1])):
                    raise ValueError("Unsourced or premature judgment")
                row.update(shutter_before_reply=used["exposure_before_return"],
                           capture_lead_s=round(end-shutter[1],6),reading_lag_s=round(lag,6))
        if cfg.get("schedule_released"):
            row.update(decision_menu(event,cfg["policy"]))
        yield row
    if issued!=sum(e["event"]=="advance" for e in timeline):
        raise ValueError("Incomplete dispatch table")


def decision_menu(event,options):
    """Rule-level availability, certificate and supported economic quote differ.

    Keep the best *risk-eligible* quote in each family, even when negative.
    W retains the current continuation. It is the zero of the comparison.
    """
    menu={}
    for mode in ("P","G"):
        names=[k for k in event["alternatives"] if k.startswith(mode)]
        joint=[k for k in names if event["checks"].get(k,{}).get("ok")]
        priced=[(k,event["scores"][k]) for k in joint if "gain_s" in event["scores"].get(k,{})]
        accepted=[(k,v) for k,v in priced if v.get("risk_delta",1.)<=0]
        value=name=""
        if not names:
            code="no-candidate"
        elif not joint:
            code="no-proof"
        elif not priced:
            code="no-price"
        elif not accepted:
            code="risk"
        else:
            name,score=min(accepted,key=lambda t:(-t[1]["gain_s"],t[0].startswith("P+G"),t[0]))
            value=round(score["gain_s"],6)
            code="eligible" if score["gain_s"]>options["margin"] else "preserve"
            if score["accepted"]!=(code=="eligible"):
                raise ValueError("Different price margin")
        menu[mode+"_status"]=code
        menu[mode+"_best"]=name
        menu[mode+"_gain_s"]=value
    selected=event["selected"]
    if selected!="W" and event["why"]=="paired-bound":
        winner=menu[selected[0]+"_gain_s"]
        values=[v for k,v in menu.items() if k.endswith("_gain_s") and v!=""]
        if (not values or winner!=max(values) or
                round(event["scores"][selected]["gain_s"],6)!=winner):
            raise ValueError("Departure lacks the largest eligible gain")
    return menu


def transport(n,method):
    """Only aggregate clocks. A reservation and a successful write differ."""
    from scripts.flexed_v8_service_phases import split
    folder=BASE/config(n)["id"]/method
    body=clock_data(folder)[1]
    grade=read(folder/"grade.json")
    rows=lines(folder/"private/robot/model_calls.jsonl")
    before=after=first=0.
    submitted=complete=setup_timeouts=0
    for call in rows:
        detail=split(call,body)
        link=detail["connection"]
        if not link:
            raise ValueError("Insufficient phase information")
        a=call["dispatched_monotonic_seconds"]
        b=call["return_monotonic_seconds"]
        t=link["marks"].get("submitted")
        submitted+=int(t is not None)
        complete+=int(detail["complete"])
        setup_timeouts+=int(detail["failure"]=="timeout" and link["last"]=="connecting")
        mid=a+t if t is not None else b
        pre=sum(max(0.,min(mid,end)-max(a,start)) for start,end,*_ in body)
        post=sum(max(0.,min(b,end)-max(mid,start)) for start,end,*_ in body)
        before+=mid-a-pre
        after+=b-mid-post
        first+=detail["blocked_pre_s"]
    if (abs(before+after-grade["wait_s"])>1e-5 or not 0<=complete<=submitted<=len(rows)
            or len(rows)!=grade["sends"]):
        raise ValueError("Unmatched service clocks")
    return dict(group=config(n)["id"],method=method,attempts=len(rows),written=submitted,
                valid_responses=complete,connecting_timeouts=setup_timeouts,
                blocked_until_write_s=round(before,6),blocked_after_write_s=round(after,6),
                blocked_until_text_s=round(first,6))


def receipt_account(events,calls,quotes,work,options,*,advisory=False):
    """Separate unsolicited defaults, certified switches and concrete movements."""
    from research.flexed_v8.dual_sensor import opposite
    uses=[r for r in events if r["event"]=="advance"]
    changes=[r for r in events if r["event"]=="return-sweep"]
    for row in changes:
        matches=[e for e in uses if e["step"]==row["step"] and e["t"]<=row["t"]
                 and e["selected"].endswith(("-known","-return"))]
        if len(matches)!=1 or "after_survey" in work and not advisory:
            raise ValueError("Unauthenticated follow-up order")
        m=matches[0]
        q=next(e for e in reversed(quotes) if e["step"]==m["step"] and e["t"]<=m["t"])
        state=q["incumbent"]
        target=m["site"]
        if not q["delayed"] or q["return_order"]!=row["order"] or sorted(row["order"])!=sorted(state["follow"]):
            raise ValueError("Incomplete conditional suffix")
        if m["selected"].endswith("-known"):
            if (state["visible"].get(opposite(target)) is not True or row["order"][0]!=target
                    or target in state["visible"]):
                raise ValueError("A claimed released task had no preceding receipt")
        elif row["order"]!=[opposite(k) for k in reversed(state["order"])]:
            raise ValueError("Undocumented return policy")
    if len(changes)!=sum(e["selected"].endswith(("-known","-return")) for e in uses):
        raise ValueError("Missing order transition")
    stored={q["step"] for q in quotes if q.get("remote_origin")}
    for q in quotes:
        if not q.get("remote_origin"):
            continue
        packet=calls[q["step"]-1]["input"]
        if ("current_image_id" in packet or packet["geometry"]["station"]!=q["remote_origin"]
                or len(packet["question_photos"])!=1 or q["remote_origin"] not in q["incumbent"]["visible"]):
            raise ValueError("A current pose was presented as historical")
    checks=[e for e in events if e.get("stage")=="receipt-exchange"]
    swaps=[e for e in checks if e["selected"]=="here-first"]
    for q in swaps:
        step=q["step"]
        if (not all(q[k]["ok"] for k in ("proof","reference","forward"))
                or q["risk_delta"]>0 or q["gain_s"]<=options["margin"]
                or q["compute_s"]>options["compute_ms"]*.001
                or not any(v["event"]=="postponed" and v["step"]==step and v["site"]==q["due"]
                           and v.get("current")==q["at"] for v in events)):
            raise ValueError("Invalid local exchange")
    def pref(key):
        if not work:
            return ""
        value=work.get(key,"omitted")
        if value not in ("omitted","each","together"):
            raise ValueError("Unrecognized grouping preference")
        return value
    return dict(controller_width=pref("on_read"),controller_follow=pref("on_follow"),
                supplied_order=len(work.get("after_survey",[])),return_swaps=len(changes),
                known_priority=sum(e["selected"].endswith("-known") for e in uses),
                paid_rechecks=len(checks),here_first=len(swaps),
                stored_jobs=len(stored),stored_commits=sum(e["step"] in stored for e in uses),
                voluntary_holds=sum(q["selected"]=="W" and q["why"]=="preserve" and
                                    any("gain_s" in v for v in q["scores"].values()) for q in quotes))


def released_account(events,work,grant,options,*,advisory=False):
    """Only a decision between the real release and its action is attributable."""
    checks=swaps=0
    seen=set()
    last={}
    for i,r in enumerate(events):
        if r["event"]=="receipt":
            last=r
            seen.update(r["accepted"])
            continue
        if r.get("stage")!="released-order":
            continue
        checks+=1
        due=r["ready"]
        if (not grant or not work or "after_survey" in work and not advisory or not last
                or not set(grant["order"])<=seen or last["t"]>r["t"]
                or last["remaining"]!=due or last["conflict"] or last["violations"]
                or set(due)&seen or len(set(due))!=len(due) or len(due)<2):
            raise ValueError("Unverified order decision")
        if r["selected"]=="hold-order":
            if r.get("before")!=r.get("order"):
                raise ValueError("A denied order was used")
            continue
        action=next((q for q in events[i+1:] if q["event"] in ("pair-follow","receipt","pair-handback")),None)
        if (r["selected"]!="reorder" or r["order"]==r["before"] or sorted(r["order"])!=sorted(due)
                or r["order"]!=r["proposed"] or sorted(r["before"])!=sorted(due)
                or not all(r[k]["ok"] for k in ("proof","reference"))
                or r["risk_delta"]>0 or r["gain_s"]<=options["margin"]
                or r["compute_s"]>=options["compute_ms"]*.001 or r["blocks"]<options["min_rows"]
                or not action or action["event"]!="pair-follow" or action["early"]
                or action["remaining"]!=due or action["step"]!=r["step"] or action["t"]<r["t"]
                or action["next"]!=r["order"][0]):
            raise ValueError("Mismatched post-release action")
        swaps+=1
    return dict(release_reviews=checks,release_swaps=swaps)


def record(n,method,version="material-01"):
    cfg=config(n)
    folder=BASE/cfg["id"]/method
    base=measure(n,method,version)
    grade=read(folder/"grade.json")
    log=folder/"private/robot"
    events=lines(log/"scheduler.jsonl")
    calls=lines(log/"model_calls.jsonl")
    if cfg.get("receipt_guard"):
        from scripts.flexed_v8_confirm_audit import context
        calls,_=context(cfg,log,calls,events)
    jobs,body,_=clock_data(folder)
    item=departure_evidence(events,grade,calls,jobs,body,cfg)
    group=next((e for e in events if e.get("stage")=="grouping"),{})
    grant=next((e for e in events if e["event"]=="pair-delegation" and e["accepted"]),{})
    first=literal_plan(calls[0].get("output") or {},method)
    widths=[len(c["input"]["question_photos"]) for c in calls if c["input"].get("question_photos")]
    quotes=[e for e in events if e["event"]=="selection" and e.get("stage") in ("pending","after-shutter")]
    taken=[e for e in events if e["event"]=="consumed-material"]
    for event in taken:
        e=next((x for x in events if x["event"]=="material-released" and x["exposure"]==event["exposure"]),None)
        packet=calls[event["step"]-1]["input"]
        if not (e and e["captured"]<=e["t"]<=event["t"] and event["photo"]==e["photo"]
                and e["photo"] in shown_ids(packet) and e["photo"]!=packet.get("current_image_id")
                and packet["geometry"]["station"]!=event["site"]):
            raise ValueError("Inconsistent historical material")
    times=[e["compute_s"] for e in events if "compute_s" in e]
    # Before transport, the shared service can have setup latency. Keep
    # it in total elapsed time and publish only its aggregate duration.
    completed=(grade["return_home"] and grade["required"]==grade["delivered"] and
               not (set(grade["failures"])-{"failed-request"}) and
               (read(folder/"result.json").get("report") or {}).get("outcome")=="accepted")
    prep=[sum((c.get("preparation_seconds") or {}).values()) for c in calls]
    setup=sum(prep)
    if setup>base["other_s"]+.01:
        raise ValueError("Pre-dispatch and service clocks overlap")
    eligible={e["step"] for e in quotes if e.get("alternatives")}
    priced={e["step"] for e in quotes if any("gain_s" in v for v in e.get("scores",{}).values())}
    if not priced<=eligible:
        raise ValueError("Price without a proposal")
    relations={}
    if cfg.get("relation_binding"):
        observations=[e for e in events if e["event"]=="relation-response"]
        confirmations=[e for e in observations if e["status"]=="confirmed"]
        if len(confirmations)>1 or bool(confirmations)!=bool(grant):
            raise ValueError("Renewed or unbound offer")
        if any(e["status"]!="omitted" for e in observations[:-1]):
            raise ValueError("Asked again after cancellation or delegation")
        # The grant sequence has its step on relation-response. It is
        # the immediate predecessor of pair-delegation on this path.
        call=confirmations[0]["step"] if grant else 0
        if grant and (call<1 or events.index(grant)!=events.index(confirmations[0])+1
                      or grant.get("step",call)!=call):
            raise ValueError("Offer and delegation are not adjacent")
        work={}
        if call:
            if call>len(calls) or calls[call-1]["input"].get("question_photos"):
                raise ValueError("A camera cannot issue a relation")
            work=calls[call-1]["output"].get("work") or {}
            if not work or confirmations[0]["step"]!=call:
                raise ValueError("No ordinary offer at handoff")
            first=literal_plan(calls[call-1]["output"],method)
        relations=dict(offer_call=call,offer_status=" ".join(e["status"] for e in observations),
             offer_compact=bool(work.get("coverage")),provided_stations=len(work.get("sweep",[])),
             observed_at_offer=confirmations[0]["visible"] if confirmations else 0,
             active_after_offer=bool(grant and widths),
             late_start=call>1,primary_ready=bool(first["planned_batch"]))
    if cfg.get("typed_guards"):
        checked=[e["kind_verified"] for e in events if e["event"]=="condition-verification"]
        relations["checked_guard"]=" ".join(checked)
        if (grant and cfg["transfer"].get("mode")!="paired"
                and (len(checked)!=1 or checked[0] not in ("typed","literal","expression"))):
            raise ValueError("No proven sensor condition")
        phase=submission_gate(n,method)
        if phase["post_write"]!=len(item["commitments"].split()) or phase["pre_write"] or phase["no_write"]:
            raise ValueError("Unverified timing of committed actions")
    advisory=False
    if grant.get("advisory"):
        from scripts.flexed_v8_row import public_controls
        from research.flexed_v8.dual_sensor import opposite
        scope=public_controls(cfg)["timing_scope"]
        if (not cfg.get("receipt_guard") or not scope.independent_follow or not scope.parallel or not scope.defer
                or not cfg["typed_guards"] or cfg["transfer"].get("scope")=="one"
                or method!="flexed" or call!=1 or not work.get("after_survey")
                or sorted(grant["follow"])!=sorted(opposite(k) for k in grant["order"])):
            raise ValueError("No authority for an explicit preference change")
        advisory=True
    if cfg.get("receipt_exchange"):
        relations.update(receipt_account(events,calls,quotes,work,cfg["policy"],advisory=advisory))
    if cfg.get("schedule_released"):
        relations.update(released_account(events,work,grant,cfg["policy"],advisory=advisory))
    if cfg.get("certify_implicit"):
        alts=[r for r in events if r["event"]=="certified-alternative"]
        if (len(alts)>1 or alts and ("after_survey" in work and not advisory or not grant or
            any(not a["proof"]["ok"] or a["rejected"]["ok"] or a["branches"]!=15 or
                sorted(a["original"])!=sorted(a["order"]) or a["admissible"]<1 or
                any(e["event"]=="receipt" and e["accepted"] and e["t"]<a["t"] for e in events)
                for a in alts))):
            raise ValueError("An unissued preference or identified scope was changed")
        decisions=[e for e in events if e.get("stage")=="released-order" and e.get("projected")]
        changes=[e for e in decisions if e["selected"]=="reorder"]
        launches=[e for e in events if e["event"]=="advance"]
        relations.update(implicit_certificates=len(alts),window_estimates=len(decisions),
            window_orders=len(changes),window_launches=sum(any(e["step"]==r["step"]+1
            and r["projected"]["origin"]==e["origin"] and r["projected"]["target"]==e["site"]
            for e in launches) for r in changes))
    return dict(base,**first,**item,**relations,delegated=bool(grant.get("accepted")),
                complete_except_transport=bool(completed),timeout_count=sum(
                    (c.get("error") or {}).get("code")=="timeout" for c in calls),
                preparation_s=round(setup,6),initial_prep_s=round(prep[0],6),
                without_prep_s=round(base["elapsed_s"]-setup,6),
                first_observed_width=widths[0] if widths else 0,question_widths=" ".join(map(str,widths)),
                width_changed=bool(group.get("changed")),width_status=group.get("why","none"),
                checked_jobs=len({v["step"] for v in quotes}),eligible_jobs=len(eligible),priced_jobs=len(priced),
                waiting_quotes=sum(e["selected"]=="W" for e in quotes),
                recalculated=len(quotes)-len({e["step"] for e in quotes}),
                archived_reads=len(taken),archived_delivered=sum(
                    grade["evidence"].get(e["site"],{}).get("source")==e["photo"] for e in taken),
                never_read=sum(e["event"]=="unused-material" for e in events),
                repairs=sum(e["event"]=="clarify-existing" for e in events),
                handbacks=sum(e["event"]=="pair-handback" for e in events),
                max_check_ms=round(max(times,default=0)*1000.,6),calculations=len(times),
                over_budget=sum(t>cfg["policy"]["compute_ms"]*.001 for t in times))

def build(groups=GROUPS,protocol=PROTOCOL,version="material-01"):
    verify_protocol(groups,protocol)
    return [record(n,m,"guarded-01" if n in CONTINUATIONS else version)
            for n in groups for m in config(n)["order"]]


def public(file=PUBLIC,groups=GROUPS,version="material-01"):
    rows=check_csv(file)
    if [(r["group"],r["method"]) for r in rows]!=[
            (config(n)["id"],m) for n in groups for m in config(n)["order"]]:
        raise ValueError("Missing comparison or wrong order")
    for r in rows:
        qty=lambda k:int(r[k])
        if "offer_call" in r:
            if (not 0<=qty("offer_call")<=qty("dispatched") or (r["delegated"]=="True")!=(qty("offer_call")>0)
                    or (r["late_start"]=="True")!=(qty("offer_call")>1)
                    or (r["active_after_offer"]=="True")!=(qty("offer_call")>0 and qty("readers")>0)
                    or qty("provided_stations")>4 or qty("observed_at_offer")>8
                    or (r["method"]!="flexed" and (r["offer_status"] or qty("offer_call")))):
                raise ValueError("Invalid ordinary handoff")
        if version in ("release-01","transfer-02") and (not 0<=qty("release_swaps")<=qty("release_reviews")
                or qty("release_reviews") and (r["method"]!="flexed" or qty("supplied_order")>0)):
            raise ValueError("Inconsistent release accounting")
        widths=list(map(int,r["question_widths"].split()))
        expected="guarded-01" if int(r["group"][-2:]) in CONTINUATIONS else version
        if (r["version"]!=expected or not 0<=qty("priced_jobs")<=qty("eligible_jobs")<=qty("checked_jobs")
                or not 0<=qty("second_legs")<=min(qty("local_legs"),qty("next_legs"))
                or not 0<=qty("archived_delivered")<=qty("archived_reads")
                or not 0<=qty("local_adopted")<=qty("local_legs")
                or not 0<=qty("next_adopted")<=qty("next_legs")
                or not 0<=qty("optional_adopted")<=qty("optional_legs")
                or sum(qty(k) for k in ("known_next","reordered_due","optional_legs","unclassified"))!=qty("early")
                or qty("local_legs")+qty("next_legs")!=qty("early")
                or qty("local_adopted")+qty("next_adopted")!=qty("adopted")
                or r["complete_except_transport"] not in ("True","False")
                or r["passed"]=="True" and r["complete_except_transport"]!="True"
                or r["complete_except_transport"]=="True" and (
                    r["errors"] not in ("","failed-request") or r["returned"]!="True" or qty("delivered")!=qty("required"))
                or not 0<=qty("timeout_count")<=qty("failed_calls")
                or len(r["commitments"].split())!=qty("early")
                or float(r["evidenced_overlap_s"])>float(r["overlap_s"])+.00001
                or qty("repairs") not in (0,1) or qty("dispatched")>14
                or len(widths)!=qty("readers") or any(w not in (1,2,3,4) for w in widths)
                or len(r["roles"])!=qty("dispatched") or r["roles"].count("R")!=len(widths)
                or float(r["max_check_ms"])>float(r["decision_ms"])+.0001
                or not 0<=float(r["initial_prep_s"])<=float(r["preparation_s"])<=float(r["other_s"])+.01
                or abs(float(r["elapsed_s"])-float(r["preparation_s"])-float(r["without_prep_s"]))>.0001
                or abs(sum(float(r[k]) for k in COSTS)-float(r["elapsed_s"]))>.0001
                or r["method"]!="flexed" and (qty("early") or qty("checked_jobs") or r["delegated"]=="True")):
            raise ValueError("Inconsistent attribution or clock")
    return rows


def summary(rows):
    data=breakdown(rows)
    for method in ARM:
        arm=[r for r in rows if r["method"]==method]
        data["arms"][method]["complete_except_transport"]=sum(r["complete_except_transport"]=="True" for r in arm)
        data["arms"][method]["averages_all"]={
            k:mean(float(r[k]) for r in arm) for k in ("elapsed_s","restricted_s","wait_s",
                "dispatched","body_s","decision_ms","shots","overlap_s","preparation_s","without_prep_s")}
    arm=[r for r in rows if r["method"]=="flexed"]
    data["decisions"]={k:sum(int(r[k]) for r in arm) for k in ("checked_jobs","eligible_jobs",
       "priced_jobs","early","adopted","local_legs","local_adopted","second_legs","archived_reads",
       "archived_delivered","over_budget")}
    data["decisions"]["archived_in_strict"]=sum(int(r["archived_delivered"]) for r in arm if r["passed"]=="True")
    return data


def main():
    parser=ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--table",type=Path)
    family=parser.add_mutually_exclusive_group()
    family.add_argument("--relations",action="store_true")
    family.add_argument("--typed",action="store_true")
    family.add_argument("--shared",action="store_true")
    family.add_argument("--receipt",action="store_true")
    family.add_argument("--forecast",action="store_true")
    family.add_argument("--release",action="store_true")
    family.add_argument("--transfer",action="store_true")
    parser.add_argument("--choices",type=Path,help="Compare decisions, actual launches and exact capture / read clocks")
    parser.add_argument("--clocks",type=Path,help="Audit local writes. Default covers the first two cohorts together")
    args=parser.parse_args()
    groups,signature,version,default=((RELATION_GROUPS,RELATION_PROTOCOL,"relation-01",RELATION_PUBLIC)
            if args.relations else (GROUPS,PROTOCOL,"material-01",PUBLIC))
    if args.typed:
        groups,signature,version,default=STRUCTURED_GROUPS,TYPED_PROTOCOL,"typed-01",TYPED_PUBLIC
    if args.shared:
        groups,signature,version,default=EXECUTED_SHARED,GUARDED_PROTOCOL,"shared-01",SHARED_PUBLIC
    if args.receipt:
        groups,signature,version,default=RECEIPT_GROUPS,RECEIPT_PROTOCOL,"receipt-01",RECEIPT_PUBLIC
    if args.forecast:
        groups,signature,version,default=FORECAST_GROUPS,FORECAST_PROTOCOL,"forecast-01",FORECAST_PUBLIC
    if args.release:
        groups,signature,version,default=RELEASE_GROUPS,RELEASE_PROTOCOL,"release-01",RELEASE_PUBLIC
    if args.transfer:
        groups,signature,version,default=TRANSFER_GROUPS,TRANSFER_PROTOCOL,"transfer-02",TRANSFER_PUBLIC
    if args.choices:
        from csv import DictReader
        if (not args.typed and not args.shared and not args.receipt and not args.forecast and not args.release and not args.transfer) or args.clocks or args.table:
            parser.error("Select a write-clock cohort for --choices")
        build(groups,signature,version)
        entries=[event for n in groups for event in choices(n)]
        if args.write:
            save_table(args.choices,entries)
        with args.choices.open(newline="") as src:
            if list(DictReader(src))!=[{k:str(v) for k,v in item.items()} for item in entries]:
                raise ValueError("Difference from sealed decisions")
        print("Choice checks",len(entries),"launches",sum(r["dispatched"] for r in entries))
        return
    if args.clocks:
        if args.relations or args.table:
            parser.error("Use --clocks FILE for historical clocks, with --typed for the write-gated version")
        verify_protocol(groups,signature)
        if not args.typed and not args.shared and not args.receipt and not args.forecast and not args.release and not args.transfer:
            verify_protocol(RELATION_GROUPS,RELATION_PROTOCOL)
            groups+=RELATION_GROUPS
        phases=[dict(transport(n,m),**submission_gate(n,m)) for n in groups for m in config(n)["order"]]
        if args.write:
            save_table(args.clocks,phases)
        from csv import DictReader
        with args.clocks.open(newline="") as src:
            observed=list(DictReader(src))
        if observed!=[{k:str(v) for k,v in item.items()} for item in phases]:
            raise ValueError("Timing table does not match reserved jobs and write clocks")
        print("Reconciled",len(phases),"flights",
              {k:round(sum(v[k] for v in phases),6) for k in phases[0] if k not in ("group","method")})
        return
    table=args.table or default
    if args.write:
        save_table(table,build(groups,signature,version))
    rows=public(table,groups,version)
    if args.audit and rows!=[{k:str(v) for k,v in r.items()} for r in build(groups,signature,version)]:
        raise ValueError("Numerical rows do not match the sealed trials")
    print(json.dumps(summary(rows),indent=2))


if __name__=="__main__":
    main()
