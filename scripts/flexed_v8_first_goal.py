"""Check the original choice only against this controller's own later photo.

A later independently verified grade cannot change a proposal, reading,
camera identity, policy class or outcome used for this calibration.
"""
from argparse import ArgumentParser
from collections import defaultdict
import ast
from math import isfinite
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.mobile import distance,resolve_station
from research.flexed_v8.dual_sensor import TwoViews
from research.flexed_v8.reference import statements
from scripts.flexed_v8_entry_pace import FULL,ARM,read,lines,root,layout_checks,digest,save

SITES=("S1","S2","S3","S4")
REGISTER="1f54b8fb900f7e6eb0829a8beb4e757faeae3d32cfe68f7a0a6fb42be635e982"


def initial(arm,proposal,poses):
    if not proposal:
        return None
    if arm=="srdrone":
        tree=ElementTree.fromstring(proposal["xml"])
        for node in tree.iter():
            if len(node):
                continue
            # The ordinary zero-record opening may test the empty ledger.
            if node.tag=="Visible" and node.get("name")=="found":
                continue
            return node.get("name") if node.tag=="Inspect" else None
        return None
    if arm=="typefly":
        line=statements(proposal["program"],True)[0]
        step,=ast.parse(line).body
        call=step.value
        if (isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
               and call.func.id=="i" and len(call.args)==1 and not call.keywords):
            return ast.literal_eval(call.args[0])
        return None
    action=proposal.get("action",{})
    return resolve_station(action["goal"],poses) if action.get("type")=="move" else None


def evidence(directory,seals,job,site,token):
    ids=shown_ids(job["input"])
    if (len(ids)!=len(job["image_sha256"]) or ids.count(token)!=1
        or not isinstance(token,str) or not token.startswith("onboard_") or not token[8:].isdigit()):
        raise ValueError("Missing or ambiguous attachment")
    path="private/robot/"+token
    for ext in (".jpg",".json"):
        if digest(directory/(path+ext))!=seals[path+ext]:
            raise ValueError("Changed exposure")
    source=read(directory/(path+".json"))
    stamp=job["dispatched_monotonic_seconds"]
    if (not source["camera_begin"]<=source["received"]<=stamp or not isfinite(stamp) or
            source["key"]!=site or source["image_id"]!=token or
            source["sha256"]!=seals[path+".jpg"] or source["sha256"]!=job["image_sha256"][ids.index(token)]):
        raise ValueError("Not a prior photo of this site")
    return source


def result(jobs,events,goal,spec,folder,seals,epoch):
    for event in events:
        if event["event"]!="receipt" or goal not in event["accepted"]:
            continue
        slot=event["call"]
        service=jobs[slot-1]
        if slot<=1 or event.get("violations") or event.get("conflict") or (
                        service["return_monotonic_seconds"]>event["t"]):
            raise ValueError("Invalid candidate agreement")
        matches=[]
        for item in service["output"].get("records",[]):
            if item.get("object_id")!=goal:
                continue
            key,val=spec.fields(item,SITES)[0]
            if (key!=goal or type(val["possible"]) is not bool or
                val["possible"]!=(val["asset_id"]==spec.target)):
                raise ValueError("Not an identification")
            token=item["evidence_image_id"]
            if token not in event.get("source_ids",[]):
                raise ValueError("Unattached receipt")
            photo=evidence(folder,seals,service,goal,token)
            if photo["epoch"]!=epoch:
                raise ValueError("Changed observation epoch")
            matches.append(val["possible"])
        answer,=matches
        return slot,answer,service["instructions_sha256"]
    return None,None,None


def observation(n,cfg,arm):
    folder=root(n)/arm
    seals=read(folder/"digests.json")
    logs=folder/"private/robot"
    jobs=lines(logs/"model_calls.jsonl")
    events=lines(logs/"scheduler.jsonl")
    flight=lines(folder/"private/flight/flight.jsonl")
    spec=TwoViews.public(cfg["transfer"],cfg["instruction"])
    first=jobs[0]
    info=first["input"]
    if (info["authorized_task"]!=cfg["instruction"] or info["records"] or
            info["geometry"]["station"]!="H" or info.get("question_photos")):
        raise ValueError("Not an ordinary opening")
    photo=evidence(folder,seals,first,"H",info["current_image_id"])
    poses=info["scene_conditions"]["service_poses"]
    loc=info["geometry"]["position"]
    order=sorted(SITES,key=lambda k:distance(poses[k],loc))
    if distance(poses[order[0]],loc)+.06>=distance(poses[order[1]],loc):
        raise ValueError("No unique nearest point")
    answer=first.get("output")
    goal=initial(arm,answer,poses)
    arrived=next((v["key"] for v in flight if v["event"]=="move_end"),None)
    if goal not in SITES and (answer or not first.get("error")):
        raise ValueError("Unresolved move")
    slot,positive,reader=result(jobs,events,goal,spec,folder,seals,photo["epoch"])
    denial=jobs[1]["input"].get("last_tool_feedback") if len(jobs)>1 else None
    offer=next((r for r in events if r["event"]=="pair-delegation" and r["accepted"]),None)
    pending=next((r for r in events if r["event"]=="selection" and r.get("stage")=="pending"
                            and r["step"]==2),None)
    approved=bool(offer and pending and offer["order"][0]==goal and
                  slot==2 and offer["t"]<=jobs[1]["dispatched_monotonic_seconds"]<=pending["t"] and
                  set(pending.get("alternatives",()))>={"G","P"})
    return dict(group=n,arm=arm,prompt=first["instructions_sha256"],reader=reader,
          rich="measured_surface_grid" in info["geometry"],goal=goal,first_arrival=arrived,
          issue=(denial or {}).get("error_type") if arrived!=goal else None,
          stationary_nearest=(goal==order[0]) if goal else None,accepted_at=slot,hit=positive,
          delegation=bool(offer),both_allowed=approved,pending=pending["selected"] if pending else None,
          opening_photo=photo["sha256"])


def primary():
    if digest(Path("docs/FLEXED_V8_FIRST_GOAL_PROTOCOL.md"))!=REGISTER:
        raise ValueError("Changed review")
    results=[]
    for n in FULL:
        folder=root(n)
        cfg=read(folder/"registration.json")["config"]
        t=cfg["transfer"]
        if t.get("scope")!="one" or t.get("mode")!="paired":
            continue
        layout_checks(folder,cfg)
        for name in ARM:
            results.append(observation(n,cfg,name))
    if [q["group"] for q in results if q["arm"]=="flexed"]!=[34,38,40,44,50,61,73,77,84]:
        raise ValueError("Incomplete single-target history")
    return results


def comparable(rows):
    versions={}
    photographs={}
    for r in rows:
        q=dict(r)
        for k in ("prompt","reader"):
            if q[k]:
                q[k]=versions.setdefault(q[k],"interface-%02d"%(len(versions)+1))
        key=q["group"],q.pop("opening_photo")
        q.update(frame=photographs.setdefault(key,len(photographs)+1))
        yield q


def scored(row):
    """For the final historical summary only. Keep judgments out of prediction."""
    folder=root(row["group"])/row["arm"]
    grade=folder/"grade.json"
    if digest(grade)!=read(folder/"digests.json")["grade.json"]:
        raise ValueError("Changed independent outcome")
    value=read(grade)
    return dict(row,strict=value["strict"],capped=value["restricted_s"],elapsed=value["elapsed_s"],
                calls=value["sends"],wait=value["wait_s"])


def report(rows):
    groups=defaultdict(list)
    for v in rows:
        for k in (("all","all"),("formula",v["prompt"]),
                  ("goal","nearest" if v["stationary_nearest"] else "different" if v["goal"] else "absent")):
            groups[(v["arm"],)+k].append(v)
    for (arm,category,state),subset in groups.items():
        yield dict(arm=arm,category=category,state=state,flights=len(subset),
             proposed=sum(bool(x["goal"]) for x in subset),
             actual=sum(x["goal"]==x["first_arrival"] and bool(x["goal"]) for x in subset),
             verified=sum(x["hit"] is not None for x in subset),
             hit=sum(x["hit"] is True for x in subset),active=sum(x["both_allowed"] for x in subset),
             active_hits=sum(x["both_allowed"] and x["hit"] is True for x in subset),
             done=sum(bool(x["strict"]) for x in subset),
             **{k:mean(x[k] for x in subset) for k in ("elapsed","capped","calls","wait")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--prefix",type=Path)
    a=p.parse_args()
    observations=list(comparable(primary()))
    rows=[scored(x) for x in observations]
    table=list(report(rows))
    for row in table:
        if row["category"]=="all":
            print(row)
    print([(r["group"],r["delegation"],r["both_allowed"],r["pending"]) for r in observations
          if r["arm"]=="flexed"])
    if a.prefix:
        a.prefix.parent.mkdir(parents=True,exist_ok=True)
        save(a.prefix,"ORIGINS",rows)
        save(a.prefix,"TOTALS",table)
