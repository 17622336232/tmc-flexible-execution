"""Independent released readouts, under a second explicit permission.

This policy option is for an uncommitted task proposal only. Never patch
the interpreter of a committed behavior tree or default user orders.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8.scalar_read import shape
from research.flexed_v8.paired_support import supported
from scripts import flexed_v8_same_plan as same
from scripts.flexed_v8_chronology import first,trials,controls,compare,checked_write,save

RULE=Path("docs/FLEXED_V8_INDEPENDENT_WORK.md")
LOCK="236fc400bb12576accddc9d3c4d59d10a7163251d78e2f775badb32b46dee030"
SAVED="4c47d9039835c57698e449616758be96ebd12aa31cb487534906749d85c32efa"
BASE=first.HOME/"same01.jsonl"
METHODS=("flexed","locked","srdrone","typefly")


def authority(scope,policy,camera):
    return (scope is not None and scope.camera==camera and scope.independent_follow is True
            and scope.parallel is True and scope.defer is True and scope.combine is True
            and not getattr(camera,"single_target",False) and not getattr(camera,"pair_sources",False)
            and all(policy.get(k) is True for k in ("scalar_camera","typed_camera","typed_guards",
                "relation_binding","schedule_released","retain_explicit"))
            and not policy.get("width_preference") and not policy.get("retained_group"))


def provision(task):
    start=perf_counter()
    cfg,menus,terrain,end,tree,signal,scope,origin=same.load(80,task)
    program=menus["flexed"]
    sensor=program.settings["inspection"]
    flags=program.settings["policy"]
    if not authority(scope,flags,sensor) or not same.bridge.convert(tree,cfg["instruction"],scope):
        return None
    code=shape(sensor,sensor.name("D1"))
    bank=program.history["scalar_bank"]
    if (code not in flags["scalar_shapes"] or code not in supported(bank,4)
            or flags["min_rows"]!=4 or flags["compute_ms"]!=40):
        return None
    flags=dict(flags,retain_explicit=False)
    program=replace(program,settings=dict(program.settings,policy=flags))
    data=cfg,dict(menus,flexed=program),terrain,end,tree,signal,scope,origin
    return data,perf_counter()-start


def setup():
    if first.digest(RULE)!=LOCK or first.digest(BASE)!=SAVED:
        raise ValueError("Changed pairing")
    before=same.prior.context(80)
    tag=same.build()
    source=first.lines(BASE)
    if any(v["tag"]!=tag for v in source) or len(source)!=len(list(same.agenda())):
        raise ValueError("Missing original plan or different pricing version")
    fixed=[dict(v,arm="locked") for v in source if v["cut"]==80 and v["variant"]=="augmented"]
    if [trials.identity(v)[:-1]+("flexed",) for v in fixed]!=before[2]:
        raise ValueError("Different tasks")
    eligible={n for n in set(v["task"] for v in fixed) if provision(n)}
    peers=[v for v in before[1] if v["arm"] in ("srdrone","typefly","reverse-srdrone")]
    build=sha256((tag+LOCK+SAVED+first.digest(Path(__file__))).encode()).hexdigest()
    return fixed,eligible,peers,build


def validate(a,b):
    if not a["complete"] or not b["complete"]:
        return "incomplete"
    left,right=a["observed"],b["observed"]
    if (left[0]!=right[0] or sorted(left[1:])!=sorted(right[1:]) or a["calls"]!=b["calls"]
            or not a["reviewed"] or not b["reviewed"] or a["legs"][:4]!=b["legs"][:4]
            or a["legs"][-1]!="H" or b["legs"][-1]!="H"):
        raise ValueError("Different duties, group, release scope or final condition")
    return "same" if left==right else "reordered"


def evaluate(old):
    n=old["task"]
    job=trials.identity(old)[:-1]+("flexed",)
    offer,overhead=provision(n)
    def issued(cut,task):
        if (cut,task)!=(80,n):
            raise ValueError("Different task origin")
        return offer
    with patch.object(same,"load",issued):
        row=same.row((80,job,"augmented"))
    if row["complete"]:
        row.update(elapsed=row["elapsed"]+overhead,cpu_ms=row["cpu_ms"]+overhead*1000)
        if row["elapsed"]>720 or row["adapt_s"]+overhead>.04:
            row.update(complete=False,reason="overrun-verifying-commutativity")
    return dict(row,activation_s=overhead,observed_change=validate(row,old))


def run(path):
    start=perf_counter()
    fixed,eligible,_,tag=setup()
    loaded=perf_counter()
    count=0
    with path.open("x") as out:
        for v in fixed:
            if v["task"] not in eligible:
                continue
            print(json.dumps(dict(evaluate(v),build=tag),allow_nan=False),file=out,flush=True)
            count+=1
    checked_write(Path(str(path)+".times"),dict(hash=first.digest(path),build=tag,decisions=count,
          reused=len(fixed)-count,elapsed_s=perf_counter()-start,setup_s=loaded-start,requests=0))


def report(path,prefix):
    fixed,eligible,peers,tag=setup()
    rows=first.lines(path)
    meta,=first.lines(Path(str(path)+".times"))
    expected=[trials.identity(v)[:-1]+("flexed",) for v in fixed if v["task"] in eligible]
    if (not expected or [trials.identity(x) for x in rows]!=expected or any(
            x["actual_requests"] or x["build"]!=tag for x in rows)
            or meta["hash"]!=first.digest(path) or meta["build"]!=tag):
        raise ValueError("Different tested order scope")
    schedules={trials.identity(x)[:-1]:x for x in rows}
    found=Counter()
    items=[]
    for x in fixed:
        k=trials.identity(x)[:-1]
        y=schedules.get(k,dict(x,arm="flexed"))
        decision=validate(y,x) if k in schedules else "ineligible"
        found[y["task"],decision]+=1
        items.append(y)
    def positions():
        return [trials.identity(x)[:-1]+("flexed",) for x in fixed]
    checked=[dict(x,decisions_live=x.get("decisions_live",[])) for x in items]
    if any(x["without_overrun"]>1 for x in controls(checked,schedule=positions,treatments={})):
        raise ValueError("Changed initial behavior before the receipt")
    results=[]
    for title in ("all","independent"):
        population=[x for x in items+fixed+peers if title=="all" or x["task"] in eligible]
        for v in compare(population,modes=METHODS,reverse=("reverse-srdrone",),treatments={}):
            if v["weight"]=="design" and (not v["task"] or v["clock"]=="all"):
                if v["clock"]=="all" and not v["task"]:
                    print(title,v["arm"],round(v["total_s"],2),v["delivered"],v["clipped"])
                results.append(dict(v,population=title,arm=(
                    "independent-follow" if v["arm"]=="flexed" else v["arm"])))
    print(found,meta)
    save(prefix,"ORDERS",[dict(task=n,status=d,conditions=x) for (n,d),x in found.items()])
    save(prefix,"TOTAL",results)
    save(prefix,"COST",[meta])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("journal",type=Path)
    parser.add_argument("--read",type=Path)
    cfg=parser.parse_args()
    if cfg.read:
        report(cfg.journal,cfg.read)
    else:
        run(cfg.journal)
