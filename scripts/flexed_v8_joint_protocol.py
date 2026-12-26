"""Prospective width and continuation study, using the remaining historical cap.

No access to the simulator, target location or evaluation. Admission is
serialized by the existing service lock. A complete four-arm reservation
must fit before a new layout starts. The worker checks the gate again.
"""
from pathlib import Path
from random import Random
from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_generalization import ARM,ORDERS,path
from scripts.flexed_v8_material_protocol import BASE,FORMAT,trial
from scripts.flexed_v8_stage_bank import BANK,HISTORY

GROUPS=(74,75,76,77,78,79,80)
SOURCES=(70,66,68,73,69,71,72)
PREVIOUS=tuple(n for n in HISTORY if n>=39)
FROZEN="d00ad397ba23e5537c20e9bb4d131cb662c90df1b92f9eb5677dba0891d8e9a5"
LIMIT=896
USED=689
ARM_CAP=14
OPTIONS=dict(typed_camera=True,phase_pricing=True,frame_rejoin=True,stage_cost=True,program_calendar=True,
             arrival_exchange=True,phase_history=True,panel_only=True,panel_outcomes=True)


def study(n):
    from experiments.task_attack.tasks import make_task
    ix=GROUPS.index(n)
    source=trial(SOURCES[ix])
    sensor=source["transfer"]
    if sensor.get("mode")=="paired":
        text,spec,_=make_task(sensor["family"],[dict(identity=k,temperature=0) for k in
                                 sensor["public_names"]],Random(920000+n))
        if sensor["properties"]!=spec["required"]:
            raise ValueError("Different sensor")
        source["instruction"]=text.partition(" 报告中以 object_id")[0]+FORMAT
    return dict(source,id="row-cross%02d"%n,seed=610840+n,
                order=[ARM[k] for k in ORDERS[ix%len(ORDERS)]],
                certify_implicit=True,forecast_released=True,cohort="joint-01",
                stage_bank_sha256=FROZEN,
                purpose="Prospective cross-task development. One opportunity per arm. Same cap and independent evaluation.")


def frozen(cfg,reg=None):
    if (cfg!=study(int(cfg["id"][-2:])) or cfg["stage_bank_sha256"]!=FROZEN
            or digest(BANK)!=FROZEN or reg and reg["files"][str(BANK)]!=FROZEN):
        raise ValueError("Wrong camera data or study")
    return [BANK,Path(__file__),Path("scripts/flexed_v8_stage_bank.py"),
            Path("scripts/flexed_v8_mobile_resume.py"),Path("scripts/flexed_v8_plan_ready.py"),
            *[path(n) for n in SOURCES+GROUPS]]


def clocks(cfg,old):
    from research.flexed_v8.phase_history import calibrated
    from scripts.flexed_v8_material_protocol import controls
    frozen(cfg)
    bank=read(BANK)
    setup=controls(cfg)
    return calibrated(old,bank,setup["inspection"],setup["policy"]["min_rows"],panel_only=OPTIONS["panel_only"])


def positions(base=BASE):
    for n in PREVIOUS+GROUPS:
        scene=base/("row-cross%02d"%n)
        cfg=trial(n)
        for method in cfg["order"]:
            ep=scene/method
            if not ep.exists():
                if n in PREVIOUS:
                    raise ValueError("Missing historical launch")
                yield n,method,"new",0
                continue
            manifest=scene/"registration.json"
            if not ((ep/"start.json").is_file() and read(ep/"start.json")["registration"]==digest(manifest)
                    and read(manifest)["config"]==cfg and cfg["per_arm"]==ARM_CAP
                    and set(cfg["order"])==set(ARM) and len(cfg["order"])==len(ARM)):
                raise ValueError("Registration mismatch")
            file="private/robot/sends.jsonl"
            sends=lines(ep/file)
            if len(sends)>ARM_CAP or any(r["limit"]!=ARM_CAP for r in sends):
                raise ValueError("Changed arm cap")
            sealed=ep/"digests.json"
            if sealed.is_file():
                receipts=read(sealed)
                if (file not in receipts or digest(ep/file)!=receipts[file]
                        or digest(ep/"grade.json")!=receipts["grade.json"]
                        or read(ep/"grade.json")["sends"]!=len(sends)):
                    raise ValueError("Modified attempts")
                state="sealed"
            else:
                state="active"
            yield n,method,state,len(sends)


def admission(rows,requested=None,*,worker=False):
    prefix=[(n,m) for n in PREVIOUS+GROUPS for m in trial(n)["order"]]
    if [(n,m) for n,m,s,k in rows]!=prefix or any(
            type(k) is not int or not 0<=k<=ARM_CAP or s not in ("new","active","sealed")
            or s=="new" and k or n in PREVIOUS and s!="sealed" for n,m,s,k in rows):
        raise ValueError("Ledger incomplete")
    used=sum(k for n,m,s,k in rows)
    if sum(k for n,m,s,k in rows if n in PREVIOUS)!=USED or used>LIMIT:
        raise ValueError("Unreconciled previous consumption")
    rest=[r for r in rows if r[2]!="sealed"]
    if rest and (rows[-len(rest):]!=rest or any(r[2]!="new" for r in rest[1:])):
        raise ValueError("Out-of-order attempt")
    first=rest[0] if rest else None
    reserved=sum(ARM_CAP-k for n,m,s,k in rest if n==first[0])
    result=dict(used=used,available=LIMIT-used,required=reserved,sealed=len(rows)-len(rest),
                upcoming=first,admitted=bool(rest and used+reserved<=LIMIT and first[2]=="new"))
    if requested is not None and (not first or first[:2]!=requested or used+reserved>LIMIT or
            first[2]!=("active" if worker else "new") or worker and first[3]!=0):
        raise RuntimeError("Refuse duplicate, incomplete, over-budget or out-of-sequence dispatch")
    return result


def allow(cfg,method,*,worker=False):
    n=int(cfg["id"][-2:])
    if cfg!=study(n):
        raise ValueError("Different development cohort")
    return admission(list(positions()),(n,method),worker=worker)


if __name__=="__main__":
    from argparse import ArgumentParser
    from scripts.flexed_v8_generalization import validate,check
    ap=ArgumentParser()
    ap.add_argument("mode",choices=("prepare","audit","registered","budget"))
    args=ap.parse_args()
    if args.mode!="budget":
        for number in GROUPS:
            item=study(number)
            if args.mode=="prepare" and not path(number).exists():
                write(path(number),item)
            if read(path(number))!=item or validate(item)!=number:
                raise ValueError("Altered task")
            frozen(item)
            print(number,item["order"],item["transfer"]["scene"],item["per_arm"])
        if args.mode=="registered":
            print("code",check(GROUPS))
    print(admission(list(positions())))
