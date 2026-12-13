"""Read only observed robot messages/intervals. Exclude any referee or simulator truth."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import math
from statistics import median


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def percentile(values,p):
    a = sorted(values)
    if not a:
        return None
    i = p*(len(a)-1)
    lo = math.floor(i)
    return a[lo]+(i-lo)*(a[math.ceil(i)]-a[lo])


def stats(values):
    a = list(values)
    return {"n":len(a),"median":percentile(a,.5),"p90":percentile(a,.90),
            "p95":percentile(a,.95),"p99":percentile(a,.99)}


def category(path):
    # Historical protocol and task family are public context, no scored results.
    s=str(path)
    if any(v in s for v in ("/house-","/room-","/public-","/two-screens-","/crossed-screens-","procthor")):
        return "room"
    if any(v in s for v in ("crack","equipment","device","inspection")):
        return "equipment"
    if any(v in s for v in ("warehouse","inventory","box")):
        return "warehouse"
    if "campus" in s:
        return "campus"
    return "other"


def classify(request, output):
    """Joint outcome includes all requested fields where identifiable.

    Only explicit returned fields are used. Absence of a field on a normal
    movement decision is unclassified, not a negative or failed task.
    """
    if not isinstance(output,dict):
        return [],"no-response"
    findings = []
    if "items" in request:
        for field in request["items"]:
            value=output.get(field["id"])
            findings.append([field.get("category","item"),value if value in ("positive","negative") else "unknown"])
    else:
        for record in output.get("records",[]) or []:
            if isinstance(record,dict):
                for name, value in (record.get("facts") or {}).items():
                    if name in ("cracked","blocked","visible","extinguisher_present","vehicle_present"):
                        findings.append([name,("positive" if value else "negative") if type(value) is bool else "unknown"])
    if not findings:
        return [],"unclassified"
    states = {v for _,v in findings}
    if "unknown" in states:
        return findings,"unknown" if len(states)==1 else "partial"
    return findings,"positive" if "positive" in states else "negative"


def extract(roots):
    """Output a private audit index. Never send it to a model."""
    rows, clocks, inputs, seen = [], [], {}, set()
    diagnostics = Counter()
    for root in map(Path,roots):
        if not root.is_dir():
            raise ValueError("Historical data missing: "+str(root))
        for f in sorted(root.rglob("model_calls.jsonl")):
            inputs[str(f)] = digest(f)
            for no,line in enumerate(f.open(),1):
                j=json.loads(line)
                if j.get("role") != "robot":
                    diagnostics["non_robot"]+=1
                    continue
                data, answer = j["input"], j.get("output")
                code = (j.get("error") or {}).get("code")
                sig = sha256(json.dumps([j.get("started_at"),j.get("dispatched_monotonic_seconds"),
                    j.get("image_sha256"),j.get("instructions_sha256"),data],sort_keys=True).encode()).hexdigest()
                if sig in seen:
                    diagnostics["duplicates"]+=1
                    continue
                seen.add(sig)
                fields, y = classify(data,answer)
                mode = ("native" if "current_image_id" in data and "authorized_task" in data
                        else "items" if "items" in data else "scoped" if "questions" in data else "other")
                status = ("censored" if code in ("timeout","network_error","inference_cancelled_at_episode_end")
                          else "unavailable" if code in ("rate_limit_exceeded","subscription_sharing_usage_limit_exceeded")
                          else "failed" if j.get("error") or answer is None else "complete")
                measured = j.get("dispatched_monotonic_seconds") is not None and j.get("return_monotonic_seconds") is not None
                seconds = (j["return_monotonic_seconds"]-j["dispatched_monotonic_seconds"]
                           if measured else j["wall_seconds"])
                act = (answer.get("action") or {}).get("type") if isinstance(answer,dict) else None
                if not math.isfinite(seconds) or seconds < 0:
                    raise ValueError("Invalid clock")
                rows.append(dict(key=sig,file=str(f),row=no,study=root.name,
                    model=j["model"],effort=j["reasoning_effort"],phase=mode,
                    n_image=len(j.get("image_sha256",[])), family=category(f),seconds=seconds,
                    terminal_at=j["started_at"]+j["wall_seconds"],clock="dispatch-return" if measured else "outer",
                    fields=fields,outcome=y,status=status,code=code,action=act,
                    block=int(j["started_at"]//3600)))
        for f in sorted(root.rglob("timeline.jsonl")):
            inputs[str(f)] = digest(f)
            starts = defaultdict(list)
            for no,line in enumerate(f.open(),1):
                j=json.loads(line)
                event = j.get("event","")
                if event not in ("action_started","action_finished","observation_started","observation_finished",
                                 "joint_pending_capture"):
                    continue
                t=j["monotonic_seconds"]
                if event=="joint_pending_capture":
                    start=j.get("started_monotonic_seconds")
                    if start is None:
                        diagnostics["capture_without_start"]+=1
                        continue
                    name="pending-photo"
                else:
                    kind,phase=event.split("_")
                    key=(kind,j.get("step"))
                    if phase=="started":
                        starts[key].append((t,j.get("action") or kind))
                        continue
                    if not starts[key]:
                        diagnostics["orphan_finish"]+=1
                        continue
                    start,name=starts[key].pop(0)
                    if type(name) is dict:
                        name=name.get("type",kind)
                if t<start:
                    raise ValueError("Negative local duration")
                clocks.append(dict(file=str(f),row=no,action=name,family=category(f),
                                   seconds=t-start,ok=j.get("ok",True)))
            diagnostics["orphan_start"]+=sum(map(len,starts.values()))
    return dict(requests=rows,clocks=clocks,manifest=inputs,diagnostics=dict(diagnostics))


def summarize(audit):
    rows, clocks = audit["requests"],audit["clocks"]
    def counts(name):
        return dict(Counter(r[name] for r in rows))
    keys=sorted({(r['family'],r['action']) for r in clocks})
    service = {}
    for k in sorted({(r["phase"],r["n_image"]) for r in rows}):
        rr = [r for r in rows if (r["phase"],r["n_image"])==k]
        service["%s/%s"%k] = {**stats(r["seconds"] for r in rr if r["status"]=="complete"),
                              "all":len(rr),"statuses":dict(Counter(r["status"] for r in rr))}
    triggers = {}
    for field in ("cracked","visible","blocked"):
        rr = [r for r in rows if any(f==field for f,_ in r["fields"])]
        triggers[field] = dict(Counter("positive" if any(f==field and x=="positive" for f,x in r["fields"])
                                       else "unknown" if any(f==field and x=="unknown" for f,x in r["fields"])
                                       else "negative" for r in rr))
    return dict(requests=len(rows),files=len(audit["manifest"]),effort=counts("effort"),model=counts("model"),
        status=counts("status"),clock=counts("clock"),study=counts("study"), service=service,
        trigger_per_return=triggers, failures=dict(Counter(r["code"] or "unclassified" for r in rows
                                                        if r["status"]!="complete")),
        actions=len(clocks),action_failures=sum(not r["ok"] for r in clocks),
        actions_by_family={k+"/"+a:{**stats(r["seconds"] for r in clocks if r["family"]==k
                       and r["action"]==a and r["ok"]),
                       "failed":sum(1 for r in clocks if r["family"]==k and r["action"]==a and not r["ok"])}
                       for k,a in keys}, diagnostics=audit["diagnostics"])
