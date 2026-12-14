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
from scripts.flexed_v8_mobile_analysis import audit,BASE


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
    if change=="omit-cabinet":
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


def inspect(groups):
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
            result=dict(group=group,arm=name,passed=g["strict"],co_reads=evidence(ep,g),**materials(ep,g))
            if g["strict"] and name=="flexed":
                result["challenges"]=controls(ep,cfg)
                audit(ep,cfg)
            rows.append(result)
    return rows


def main():
    ap=ArgumentParser()
    ap.add_argument("groups",nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    result=inspect(args.groups)
    write(args.out,dict(scope="Post-seal checks only. No new robot executions, no new sends.",
                         rows=result,program=digest(Path(__file__))))
    print("Copies rejected",sum(len(r.get("challenges",{})) for r in result))
    for r in result:
        if r["co_reads"] or r["held_new_shells"] or r["old_detail_interruptions"]:
            print(r["group"],r["arm"],r["co_reads"],r["held_new_shells"],r["old_detail_interruptions"])


if __name__=="__main__":
    main()
