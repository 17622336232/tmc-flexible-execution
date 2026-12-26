"""Reconcile an interrupted group, issuing at most one unstarted arm.

The worker can finish a distinct replan after a skill timeout. Permit a new
position only after independent verification of each finalized single
deadline timeout. Multiple incidents need an explicit digest of all seals,
with successful intervening requests. Never retry a failed or partial arm.
A sealed, status-less connection loss additionally needs separate review,
an exact ledger, and a positive connectivity check before the next worker.
A single terminal HTTP 503 has a separate review, receipt and link check.
It can only release the next unused position. No failed work is retried.
A local per-arm cap can only close an arm with exactly the registered
number of completed replies. No limit or result may change on continuation.
"""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write


def terminal_timeout(outcome,records,send_count,timeout):
    if not records or len(records)!=send_count or outcome.get("external"):
        return False
    failures=[r for r in records if r.get("error")]
    if len(failures)!=1 or failures[0] is not records[-1]:
        return False
    last=records[-1]
    error=last["error"]
    if any(e.get("code")!="timeout" or e.get("type")!="TransportError" or e.get("status") is not None
           for e in (error,outcome.get("error") or {})):
        return False
    dt=last["return_monotonic_seconds"]-last["dispatched_monotonic_seconds"]
    return bool(abs(dt-timeout)<1 and 0<last.get("effective_timeout_seconds",0)<=timeout)


def bound_search_exclusion(ep,cfg,entry,event,later,index):
    """A completed single-target search omits negatives from the report.

    Only after seal() independently confirmed the strict failed grade,
    recognize a negative bound to the same image on the next program
    turn. Missing, changed and non-target-unrelated views remain unresolved.
    Never create evidence, turn a failure into success, or infer a slot.
    """
    from research.flexed_v8.attachments import shown_ids
    from research.flexed_v8.target_referee import named_item
    t=cfg.get("transfer") or {}
    if t.get("scope")!="one" or t.get("reference")!="from_photo":
        return False
    image=entry.get("image_id")
    key=entry.get("view")
    if (type(image) is not str or not image.startswith("onboard_") or not image[8:].isalnum()
            or key not in {"S%d"%(i+1) for i in range(cfg["count"])}):
        return False
    robot=ep/"private/robot"
    meta=read(robot/(image+".json"))
    mask=read(ep/"masks.json")[image]
    if (meta["key"]!=key or meta["image_id"]!=image or mask["site"]!=key or not mask["valid"]
            or {meta["sha256"],mask["sha256"]}!={digest(robot/(image+".jpg"))}):
        return False
    for job in (event,later):
        ids=shown_ids(job["input"])
        if (len(ids)!=len(job["image_sha256"]) or ids.count(image)!=1
                or job["image_sha256"][ids.index(image)]!=meta["sha256"]
                or meta["received"]>job["dispatched_monotonic_seconds"]):
            return False
    accepted=[r for r in lines(robot/"scheduler.jsonl")
              if r.get("event")=="receipt" and r.get("call")==index]
    if (len(accepted)!=1 or key not in accepted[0]["accepted"] or image not in accepted[0]["source_ids"]):
        return False
    hits=[]
    for row in later["output"].get("records",[]) or []:
        parsed=named_item(row,(key,),t["family"],linked={image:dict(key=key,valid=True)})
        if parsed and parsed[2]==image:
            hits.append(dict(parsed[1]))
    return len(hits)==1 and hits[0]["selected"] is False


def completed_replan(outcome,grade,records,timeout,*,sealed_search=None):
    """Recognize an already completed MiniSpec replan, never authorize a retry.

    The scorer is independently rerun by seal() before this check. The
    transport failure and full time penalty stand, even when the later,
    distinct planning turn supplied the missing evidence and reached H.
    Return the one-based *actual* dispatch of the interruption.
    """
    if (grade.get("method")!="typefly" or outcome.get("method")!="typefly"
            or grade.get("failures")!=["failed-request"] or grade.get("strict") is not False
            or not grade.get("return_home") or not grade.get("required")
            or grade["required"]!=grade.get("delivered")
            or grade.get("sends")!=len(records) or outcome.get("error") or outcome.get("external")
            or (outcome.get("report") or {}).get("outcome")!="accepted"):
        return None
    failures=[n for n,v in enumerate(records) if v.get("error")]
    if len(failures)!=1 or not 0<failures[0]<len(records)-1:
        return None
    i=failures[0]
    event=records[i]
    err=event["error"]
    later=records[i+1]
    before=event.get("input") or {}
    after=later.get("input") or {}
    stamp=records[0].get("instructions_sha256")
    if (not stamp or not (records[0].get("output") or {}).get("program")
            or not event.get("instructions_sha256") or event["instructions_sha256"]==stamp
            or later.get("instructions_sha256")!=stamp or not after.get("last_tool_feedback")
            or after.get("question_photos") or not before.get("question_photos")
            or not (later.get("output") or {}).get("program")
            or not all(q.get("output") and not q.get("error") for n,q in enumerate(records) if n!=i)
            or not all(key in err for key in ("type","status","code"))
            or err.get("type")!="TransportError" or err.get("status") is not None
            or err.get("code")!="timeout" or event.get("output")
            or set(event.get("service_phase_seconds") or {})!={"open"}
            or event.get("effective_timeout_seconds")!=timeout
            or not 0<event.get("dispatched_monotonic_seconds",0)<event.get("return_monotonic_seconds",0)
                      <=later.get("dispatched_monotonic_seconds",0)
            or not abs(event["return_monotonic_seconds"]-event["dispatched_monotonic_seconds"]-timeout)<1.):
        return None
    for x in before["question_photos"]:
        if not isinstance(x,dict) or not x.get("view"):
            return None
        if grade.get("evidence",{}).get(x["view"],{}).get("call",0)>i+1:
            continue
        if not sealed_search or not bound_search_exclusion(*sealed_search,x,event,later,i+2):
            return None
    return i+1


def local_limit(outcome,records,send_count,limit):
    """A successful transport ledger can still exhaust one controller's cap."""
    err=outcome.get("error") or {}
    if (type(limit) is not int or limit<=0 or send_count!=len(records) or send_count!=limit
            or outcome.get("external") or err.get("type")!="ModelAttemptLimitExceeded"
            or "code" not in err or "status" not in err or err["code"] is not None or err["status"] is not None):
        return False
    trace=err.get("trace")
    if not trace or not trace[-1] or trace[-1][0]!="request_budget.py":
        return False
    return all(not r.get("error") and bool(r.get("output"))
               and 0<r.get("dispatched_monotonic_seconds",0)<r.get("return_monotonic_seconds",0)
               for r in records)


def review_key(reg,seals,new):
    data=json.dumps(dict(registration=reg,contiguous_attempts=seals,next_arm=new),
                    sort_keys=True,separators=(",",":"))
    return sha256(data.encode()).hexdigest()


def admissible(history,review,key):
    """Each later incident must be separated by at least one clean receipt."""
    if not history:
        return False
    if len(history)==1:
        return review in (None,key)
    return (review==key and len(set(history))==len(history)
            and all(a+1<b for a,b in zip(history,history[1:])))


def terminal_disconnect(outcome,records,send_count,timeout):
    """Accept no HTTP error, quota error, partial answer, or unfinished request."""
    if (len(records)<2 or len(records)!=send_count or outcome.get("external") or
            any(r.get("error") or not r.get("output") for r in records[:-1])):
        return False
    last=records[-1]
    if last.get("output") or any(
            err.get("code")!="network_error" or err.get("type")!="TransportError"
            or "status" not in err or err["status"] is not None
            for err in (last.get("error") or {},outcome.get("error") or {})):
        return False
    try:
        elapsed=last["return_monotonic_seconds"]-last["dispatched_monotonic_seconds"]
        return bool(0<elapsed<=last["effective_timeout_seconds"]<=timeout)
    except (KeyError,TypeError):
        return False


def terminal_unavailable(outcome,records,send_count,timeout):
    """One confirmed final HTTP 503, preceded by clean completed responses."""
    from math import isfinite
    if (len(records)<2 or len(records)!=send_count or outcome.get("external")
            or any(r.get("error") or not r.get("output") for r in records[:-1])):
        return False
    last=records[-1]
    expected=dict(type="TransportError",code="http_error",status=503)
    info=outcome.get("error")
    if (last.get("output") is not None or last.get("error")!=expected
            or not isinstance(info,dict) or set(info)-{"trace"}!=set(expected)
            or any(info[k]!=v for k,v in expected.items())):
        return False
    previous=0.
    for row in records:
        t,b,limit=(row.get(k) for k in ("dispatched_monotonic_seconds","return_monotonic_seconds",
                                        "effective_timeout_seconds"))
        if (any(type(v) not in (int,float) or not isfinite(v) for v in (t,b,limit,timeout))
                or not previous<=t<b or not 0<b-t<=limit<=timeout):
            return False
        previous=b
    return True


def verify_link():
    """Anonymous reachability only. The worker separately checks the original plan."""
    from urllib.request import Request, build_opener, HTTPRedirectHandler
    from urllib.error import HTTPError
    from threading import Event
    from time import monotonic
    from uav_bridge.responses_transport import _ENDPOINT,_timed_https_handler
    if _ENDPOINT!="https://api.openai.com/v1/responses":
        raise ValueError("Unexpected destination")
    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self,*args):
            return None
    start=monotonic()
    marks={}
    control=dict(cancelled=Event(),simulation_clock=marks)
    handler=_timed_https_handler(control,start+8)
    try:
        with build_opener(NoRedirect(),handler).open(Request(_ENDPOINT,method="HEAD"),timeout=8):
            pass
    except HTTPError as exc:
        # An anonymous response tests this route only, not model availability.
        exc.close()
        duration=monotonic()-start
        keys=("connecting","tcp","tls","submitted")
        if (exc.code==401 and set(marks)==set(keys) and duration<=8.
                and start<=marks["connecting"]<=marks["tcp"]<=marks["tls"]<=marks["submitted"]<=start+duration):
            return dict(anonymous_head=exc.code,elapsed_s=duration,
                        connection_s={k:marks[k]-start for k in keys})
    except OSError:
        pass
    raise RuntimeError("Anonymous link did not complete. No arm or model request started.")


def check_before_start(positions,used):
    """Check the link only at a new interruption boundary, never retry.

    Once a later position has already produced a clean result, a past
    issue alone cannot trigger another check. For recovered replans keep
    the pre-existing protection against a final interruption.
    """
    if positions and positions[-1]==used:
        return verify_link()
    return None


def reconcile(path,issue=False,review=None,reviewed_disconnect=False,reviewed_unavailable=False):
    from experiments.task_attack.runtime import write_json
    from scripts.flexed_v8_row import BASE,registration,seal,check
    check()
    cfg=read(path)
    directory=BASE/cfg["id"]
    manifest=directory/"registration.json"
    reg=read(manifest)
    if {k:v for k,v in reg.items() if k!="world"}!=registration(path,cfg):
        raise ValueError("Runner or data differ from original registration")
    rows=[]
    used=0
    recovered=[]
    replanned=[]
    disconnects=[]
    unavailable=[]
    exhausted=[]
    positions=[]
    seals=[]
    new=None
    with (BASE/"service.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in cfg["order"]:
            ep=directory/name
            if not ep.exists():
                new=new or name
                continue
            if new or not (ep/"digests.json").is_file():
                raise RuntimeError("Unsettled or noncontiguous attempt")
            seal(ep,cfg)
            if read(ep/"start.json")["registration"]!=digest(manifest):
                raise ValueError("Changed worker registration")
            g=read(ep/"grade.json")
            seals.append((name,digest(ep/"digests.json")))
            rows.append(g)
            used+=g["sends"]
            outcome=read(ep/"result.json")
            calls=lines(ep/"private/robot/model_calls.jsonl")
            from scripts.flexed_v8_report import check_attempts
            sends=lines(ep/"private/robot/sends.jsonl")
            check_attempts(sends,calls,cfg["per_arm"])
            if len(sends)!=g["sends"] or any(v["limit"]!=cfg["per_arm"] for v in sends):
                raise RuntimeError("Attempt budget changed")
            if (outcome.get("error") or outcome.get("external") or any(x.get("error") for x in calls)
                    or len(calls)!=g["sends"] or "attempt-ledger" in g["failures"]):
                if g["strict"] or "attempt-ledger" in g["failures"] or g["restricted_s"]!=cfg["deadline"]:
                    raise RuntimeError("No continuation with unresolved attempt or grade")
                incident=completed_replan(outcome,g,calls,cfg["per_request"],sealed_search=(ep,cfg))
                if incident is not None:
                    positions.append(used-len(calls)+incident)
                    replanned.append(name)
                    continue
                if ("ModelAttemptLimitExceeded" in g["failures"]
                        and local_limit(outcome,calls,g["sends"],cfg["per_arm"])):
                    exhausted.append(name)
                    continue
                if "timeout" in g["failures"] and terminal_timeout(outcome,calls,g["sends"],cfg["per_request"]):
                    recovered.append(name)
                elif "network_error" in g["failures"] and terminal_disconnect(outcome,calls,g["sends"],cfg["per_request"]):
                    disconnects.append(name)
                elif ("http_error" in g["failures"] and "failed-request" in g["failures"]
                      and terminal_unavailable(outcome,calls,g["sends"],cfg["per_request"])):
                    unavailable.append(name)
                else:
                    raise RuntimeError("No continuation after unresolved external or accounting error")
                positions.append(used)
        def summarize():
            write_json(directory/"summary.json",dict(used=sum(r["sends"] for r in rows),cap=cfg["max_sends"],
                       planned=len(cfg["order"]),sealed=len(rows),rows=rows,
                       prior_timeouts_retained=recovered,prior_disconnects_retained=disconnects,
                       prior_local_limits_retained=exhausted,failed_with_later_replan=replanned,
                       terminal_503_retained=unavailable))
        if issue and new:
            summarize()
        key=review_key(digest(manifest),seals,new)
        print("sealed",len(rows),"used",used,"timeouts retained",recovered,"next",new,flush=True)
        if disconnects:
            print("terminal disconnects retained",disconnects,flush=True)
        if exhausted:
            print("local per-arm caps retained",exhausted,flush=True)
        if replanned:
            print("strict failure with a later completed replan",replanned,flush=True)
        if unavailable:
            print("terminal HTTP 503 retained",unavailable,flush=True)
        if new and (len(positions)>1 or disconnects or unavailable or exhausted or replanned):
            print("previous dispatch positions",positions,"review key",key,flush=True)
        if not issue or not new:
            return
        ok=admissible(positions,review,key) if positions else bool(exhausted)
        if (not ok or (exhausted or replanned) and review!=key or used+cfg["per_arm"]>cfg["max_sends"]):
            raise ValueError("Unreviewed seals, adjacent outages or exhausted budget")
        if disconnects:
            if not reviewed_disconnect or review!=key or len(disconnects)!=1 or len(positions)>2:
                raise RuntimeError("Independent terminal connection loss requires explicit prefix review")
        elif reviewed_disconnect:
            raise ValueError("Unexpected connection review")
        if unavailable:
            if (not reviewed_unavailable or review!=key or len(unavailable)!=1 or disconnects
                    or cfg["study"]!="development" or len(positions)>2):
                raise RuntimeError("One isolated HTTP 503 needs its own exact receipt review")
        elif reviewed_unavailable:
            raise ValueError("Unexpected HTTP 503 review")
        if "stage_bank_sha256" in cfg:
            from scripts.flexed_v8_joint_protocol import allow
            allow(cfg,new)
        if "field_clock_sha256" in cfg:
            from scripts.flexed_v8_field_protocol import allow
            allow(cfg,new)
        health=check_before_start(positions,used)
        ep=directory/new
        ep.mkdir()
        write(ep/"start.json",dict(registration=digest(manifest),parent=os.getpid(),
              supervisor=digest(Path(__file__)),previous_failed_arms=recovered+disconnects+exhausted+replanned+unavailable,
              reviewed_prefix=key,reviewed_503=unavailable,link_check=health))
        with (ep/"worker.log").open("x") as stream:
            result=subprocess.run([sys.executable,"-m","scripts.flexed_v8_row","worker",cfg["id"][4:],
                "--config",str(path),"--method",new],env={**os.environ,"FLEXED_V8_PARENT":str(os.getpid())},
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,timeout=cfg["deadline"]+210)
        if result.returncode:
            raise RuntimeError("Unsettled new worker. No automatic retry")
        seal(ep,cfg)
        g=read(ep/"grade.json")
        rows.append(g)
        summarize()
        print(new,g["strict"],g["failures"],g["sends"],g["elapsed_s"])


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("config",type=Path)
    ap.add_argument("--next-only",action="store_true")
    ap.add_argument("--reviewed-prefix",help="Exact previous seals and next arm printed by read-only reconciliation")
    ap.add_argument("--reviewed-disconnect",action="store_true",help="One settled status-less failure only, also requires the current digest")
    ap.add_argument("--reviewed-unavailable",action="store_true",help="One isolated final HTTP 503 with the current digest")
    args=ap.parse_args()
    reconcile(args.config,args.next_only,args.reviewed_prefix,args.reviewed_disconnect,args.reviewed_unavailable)
