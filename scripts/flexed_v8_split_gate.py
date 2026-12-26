"""One locked, offline admission run. An intervention is never an observed answer."""
from argparse import ArgumentParser
import fcntl
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_split_calibration import checked,FROZEN,REGISTRATION
from scripts.flexed_v8_split_trial import (
    ROOT,BASE,PREVIOUS,SENSORS,PROTOCOL,ORDER,read,write,digest,lines,digest_json)
from scripts.flexed_v8_split_rehearsal import MODES,MATCH,PHASES,trials
from scripts.flexed_v8_cohort_report import save_table

GATE=ROOT/"gate"
QUALITY=ROOT/"quality.json"
FILES=(PROTOCOL,*[Path("scripts/flexed_v8_"+name+".py") for name in
       ("split_trial","split_resume","split_calibration","split_grade","split_rehearsal","split_gate",
        "material_ablation","width_control","scalar_control","stage_control","window_clocks",
        "width_support","preference_control")],*sorted(Path("research/flexed_v8").glob("*.py")))


def passed(quality):
    out=[]
    if (quality["registration"]!=REGISTRATION or quality["spent"]!=PREVIOUS+SENSORS
            or set(quality["quality"])!=set(MATCH)):
        raise ValueError("Different study")
    for name in MATCH:
        record=quality["quality"][name]
        if record["eligible"] is True:
            if record!=dict(eligible=True,blocks=4,services=24,valid=44,measured=44,correct=44,agreement=4):
                raise ValueError("Insufficient independent checks")
            out.append(name)
    return out


def settings():
    bank=checked()
    quality=read(QUALITY)
    if (quality["history"]!=digest(FROZEN) or quality["receipts"]!=bank["receipts"]
            or quality["evaluation"]!=digest(ROOT/"accuracy.csv")):
        raise ValueError("Mismatched calibration quality")
    names=passed(quality)
    labels={k:[q["block"] for q in bank["split_history"] if q["field"]==k] for k in names}
    return dict(registration=REGISTRATION,quality=digest(QUALITY),data=digest(FROZEN),
                files={str(k):digest(k) for k in FILES},roles=labels)


def cost(r):
    return r["elapsed"]+.001*r["cpu_ms"]


def evaluate(rows,roles):
    cells={(r["n"],r["tape"],r["mask"],r["phase"],r["mode"]):r for r in rows}
    if any(len(h)!=4 or len(set(h))!=4 or name not in MATCH for name,h in roles.items()):
        raise ValueError("Ambiguous cohort")
    want={(MATCH[k],b,format(m,"04b"),p,method) for k in roles for b,m,p,method in
          product(roles[k],range(16),PHASES,MODES)}
    if set(cells)!=want or len(cells)!=len(rows):
        raise ValueError("An arm or decision is missing or duplicated")
    stats=[]
    approved=[]
    for name in roles:
        task=MATCH[name]
        focus=[r for r in rows if r["n"]==task]
        group={(x["tape"],x["mask"],x["phase"]):x for x in focus if x["mode"]=="policy"}
        safe=all(r["complete"] is True and r["thin"]==r["missing"]==0 and
                1<=r["calls"]<=14 and 0.<=r["travel"]<=240. and 0.<=r["wait"]<=r["elapsed"]<=720.
                and isfinite(r["cpu_ms"]) and r["cpu_ms"]>=0
                and r["delivered"]==4+r["mask"].count("1")
                and (r["mode"] not in ("all-four","each","three-one") or r["mode"]==r["width"])
                for r in focus)
        def gain(keys,control):
            return mean(cost(cells[(task,)+k+(control,)])-cost(group[k]) for k in keys)
        widths={r["width"] for r in group.values()}
        changed=all(r["changed"] and r["proof"] for r in group.values()) and widths in (
                {"three-one"},{"all-four"})
        avg=gain(group,"each")
        smallest=min(gain([k for k in group if k[-1]==phase],"each") for phase in PHASES)
        if changed and safe and avg>.25 and smallest>=0.:
            approved.append(name)
        for part in ("all",*PHASES,*roles[name]):
            keys=[k for k in group if part=="all" or part==k[-1] or part==k[0]]
            for control in MODES:
                data=[cells[(task,)+k+(control,)] for k in keys]
                def avg_value(fn):
                    return round(mean(fn(r) for r in data),6)
                stats.append(dict(field=name,condition=part,arm=control,total=len(data),
                     approved=name in approved,safe=safe,changed=sum(bool(r["changed"]) for r in data),
                     cut=sum(r["width"]=="three-one" for r in data),
                     all_four=sum(r["width"]=="all-four" for r in data),expired=sum(r["expired"] for r in data),
                     seconds=avg_value(cost),blocked_s=avg_value(lambda r:r["wait"]),
                     calls=avg_value(lambda r:r["calls"]),motion_s=avg_value(lambda r:r["travel"]),
                     cpu_ms=avg_value(lambda r:r["cpu_ms"]),advance=avg_value(lambda r:r["G"]),
                     material=avg_value(lambda r:r["P"]),used=avg_value(lambda r:r["adopted_P"]),
                     policy_gain_s=round(gain(keys,control),6)))
    return dict(eligible=bool(approved),approved=approved,compared=len(rows)),stats


def summarize(root,plan):
    from csv import DictReader
    rows=lines(root/"traces.jsonl")
    result,stats=evaluate(rows,plan["roles"])
    table=root/"comparison.csv"
    if stats:
        if not table.exists() or list(DictReader(table.read_text().splitlines()))!=[
                {k:str(v) for k,v in z.items()} for z in stats]:
            raise ValueError("Unbound summary")
    files=["start.json","traces.jsonl"]+(["comparison.csv"] if stats else [])
    return dict(result,files={f:digest(root/f) for f in files})


def confirmed():
    plan=settings()
    if read(GATE/"start.json")!=plan:
        raise ValueError("Changed preliminary inputs")
    result=summarize(GATE,plan)
    if result!=read(GATE/"decision.json"):
        raise ValueError("Changed decision")
    return result


def run():
    plan=settings()
    data=checked()
    GATE.mkdir(exist_ok=False)
    write(GATE/"start.json",plan)
    with (GATE/"traces.jsonl").open("x",encoding="utf-8") as f:
        for role in plan["roles"]:
            for r in trials(role,data):
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    if settings()!=plan:
        raise ValueError("Files changed during rehearsal")
    result,stats=evaluate(lines(GATE/"traces.jsonl"),plan["roles"])
    if stats:
        save_table(GATE/"comparison.csv",stats)
    write(GATE/"decision.json",summarize(GATE,plan))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("run","verify"))
    args=p.parse_args()
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=="run":
            run()
        print(confirmed())
