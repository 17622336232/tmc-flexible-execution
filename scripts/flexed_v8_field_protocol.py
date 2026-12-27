"""Versioned second seven-task development comparison. No model calls here.

The previous limit is an immutable historical fact. Check the closed
experiments AND the separately metered calibration before every new arm.
Admission is serialized under the experiment lock by the caller.
"""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from random import Random
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_generalization import path,ARM,ORDERS
from scripts.flexed_v8_joint_protocol import (BASE,BANK,FROZEN,OPTIONS,ARM_CAP,study as old,
                                              positions as old_positions,admission as old_admission)
from scripts.flexed_v8_material_protocol import FORMAT

GROUPS=tuple(range(81,88))
SOURCES=tuple(range(74,81))
VERSION="field-02"
LIMIT=1288
PREVIOUS=895
PRIVATE=BASE/"camera-contract-01"
SIGNS=PRIVATE/"search-history.json"
SIG_HASH="bf6cbf7b10cde0b0837fdb37fa569c0d231a91d2415dd6602efa8471727046f3"
SUBMISSIONS=PRIVATE/"paired-history.json"
SUB_HASH="fe2a5a73bf59eb975f2cfe64ec7b74b0f88c265f4209fc8b9d5bd1934ba4561b"
LAST=BASE/"joint-01/closeout.json"
LAST_HASH="4adb1b263fc1b78c82c3c14231303c6e8968e1dff477df7c10afc7eb08ba1f13"
PRIOR_REG="139cac3bb04cd3871721b210ed8dea4a4444586847c6e27bf3dee5aefe117974"
PROTOCOL=Path("docs/FLEXED_V8_FIELD_PROTOCOL.md")


def study(n):
    from experiments.task_attack.tasks import make_task
    i=GROUPS.index(n)
    cfg=old(SOURCES[i])
    t=cfg["transfer"]
    if t.get("mode")=="paired":
        sentence,spec,_=make_task(t["family"],[dict(identity=k,temperature=0) for k in t["public_names"]],
                                  Random(920000+n))
        if (t["properties"]!=spec["required"] or bool(spec.get("target"))!=(t["scope"]=="one")):
            raise ValueError("Changed predicate scope")
        cfg["instruction"]=sentence.partition(" 报告中以 object_id")[0]+FORMAT
    if cfg.pop("stage_bank_sha256")!=FROZEN:
        raise ValueError("Changed archive")
    # Rotate the first arm across both sets of seven layouts.
    return dict(cfg,id="row-cross%02d"%n,seed=610840+n,cohort=VERSION,receipt_guard=True,
                order=[ARM[k] for k in ORDERS[(i+len(SOURCES))%len(ORDERS)]],
                field_clock_sha256=FROZEN,search_clock_sha256=SIG_HASH,
                purpose="Predeclared matched development. Fresh layouts and replies, no interim protocol edits.")


def controls(cfg):
    if "mission_clock_sha256" in cfg:
        from scripts.flexed_v8_mission_protocol import controls as selected
        return selected(cfg)
    if cfg.get("id") in ("row-cross92","row-cross93","row-cross94"):
        from scripts.flexed_v8_split_protocol import controls as selected
        return selected(cfg)
    if "choice_bank_sha256" in cfg:
        from scripts.flexed_v8_choice_protocol import controls as selected
        return selected(cfg)
    if cfg!=study(int(cfg["id"][-2:])):
        raise ValueError("Changed task, authority or policy")
    index=GROUPS.index(int(cfg["id"][-2:]))
    return common_controls(cfg,old(SOURCES[index]))


def common_controls(cfg,source):
    from scripts.flexed_v8_material_protocol import controls as material
    from scripts.flexed_v8_timing_protocol import controls as issued
    # Use the previous policy switches. Rebind the sensor and the
    # instruction hash from the CURRENT task, including any new target.
    c=issued(cfg)
    previous=material(source)
    c["policy"]=previous["policy"]
    if cfg["local_photography"]:
        from research.flexed_v8.conditional_material import LocalCamera
        c["inspection"]=LocalCamera.load(cfg["transfer"])
        c["timing_scope"]=replace(c["timing_scope"],camera=c["inspection"])
    c["timing_scope"]=replace(c["timing_scope"],independent_follow=True)
    c["policy"].update(OPTIONS,independent_follow=True,strict_search_history=True,confirm_status=True)
    return c


def inputs(cfg,registration=None):
    if "mission_clock_sha256" in cfg:
        from scripts.flexed_v8_mission_protocol import inputs as selected
        return selected(cfg,registration)
    if cfg.get("id") in ("row-cross92","row-cross93","row-cross94"):
        from scripts.flexed_v8_split_protocol import inputs as selected
        return selected(cfg,registration)
    if "choice_bank_sha256" in cfg:
        from scripts.flexed_v8_choice_protocol import inputs as selected
        return selected(cfg,registration)
    if cfg!=study(int(cfg["id"][-2:])):
        raise ValueError("Different version")
    expected={BANK:FROZEN,SIGNS:SIG_HASH,SUBMISSIONS:SUB_HASH,LAST:LAST_HASH,
              PRIVATE/"registration.json":PRIOR_REG}
    for f,h in expected.items():
        if digest(f)!=h or registration and registration["files"].get(str(f))!=h:
            raise ValueError("Changed identity or readout data")
    return [Path(__file__),PROTOCOL,*expected,*[path(n) for n in SOURCES+GROUPS],
            *[Path("scripts/flexed_v8_"+v+".py") for v in ("mobile_resume","plan_ready","sensor_projection",
              "sensor_trial","search_history","joint_protocol","stage_bank","scalar_bank","sensor_report")]]


def calibrate(cfg,history,registration):
    if "mission_clock_sha256" in cfg:
        from scripts.flexed_v8_mission_protocol import calibrate as selected
        return selected(cfg,history,registration)
    if cfg.get("id") in ("row-cross92","row-cross93","row-cross94"):
        from scripts.flexed_v8_split_protocol import calibrate as selected
        return selected(cfg,history,registration)
    if "choice_bank_sha256" in cfg:
        from scripts.flexed_v8_choice_protocol import calibrate as selected
        return selected(cfg,history,registration)
    from research.flexed_v8.phase_history import calibrated
    inputs(cfg,registration)
    c=controls(cfg)
    h=calibrated(history,read(BANK),c["inspection"],c["policy"]["min_rows"],panel_only=True)
    # The separate scalar instrument is only a synchronous confirmation.
    # Its measured times are never treated as primary waiting histories.
    return dict(h,identity_bank=read(SIGNS))


def reconcile_prior():
    from scripts.flexed_v8_sensor_trial import audit
    from scripts.flexed_v8_scalar_bank import checked
    from scripts.flexed_v8_search_history import history
    closed=old_admission(list(old_positions()))
    if (digest(LAST)!=LAST_HASH or closed!=read(LAST)["consumption"] or closed["used"]!=858
            or closed["upcoming"] or digest(PRIVATE/"registration.json")!=PRIOR_REG):
        raise ValueError("Prior natural comparison did not settle")
    for key,info in read(LAST)["arms"].items():
        d=BASE/old(int(key))["id"]
        if digest(d/"registration.json")!=info["reg"] or any(
                digest(d/m/"digests.json")!=info["seals"][m] for m in ARM):
            raise ValueError("Prior receipts changed")
    spent=sum(j["n"] for j in audit(read(PRIVATE/"registration.json")))
    if (spent!=37 or closed["used"]+spent!=PREVIOUS or checked(SUBMISSIONS)["count"]!=spent
            or read(SIGNS)!=history()):
        raise ValueError("Calibration or ledger mismatch")
    return closed["used"]+spent


def positions(base=BASE):
    yield from read_positions(GROUPS,study,base)


def read_positions(layouts,make,base):
    for n in layouts:
        cfg=make(n)
        directory=base/cfg["id"]
        manifest=directory/"registration.json"
        for m in cfg["order"]:
            ep=directory/m
            if not ep.exists():
                yield n,m,"new",0
                continue
            if (not manifest.is_file() or read(manifest)["config"]!=cfg or
                    read(ep/"start.json")["registration"]!=digest(manifest)):
                raise ValueError("Unverified start")
            source="private/robot/sends.jsonl"
            sends=lines(ep/source)
            if any(x["limit"]!=ARM_CAP for x in sends):
                raise ValueError("Unexpected request budget")
            state="active"
            if (ep/"digests.json").is_file():
                records=read(ep/"digests.json")
                if (any(digest(ep/k)!=records[k] for k in ("start.json","grade.json",source,
                        "private/robot/model_calls.jsonl","private/robot/scheduler.jsonl"))
                        or len(sends)!=read(ep/"grade.json")["sends"]):
                    raise ValueError("Modified or incomplete natural attempt")
                state="sealed"
            yield n,m,state,len(sends)


def admission(previous,rows,requested=None,*,worker=False):
    return ordered_admission(previous,rows,requested,worker,PREVIOUS,LIMIT,GROUPS,study)


def ordered_admission(previous,rows,requested,worker,expected,limit,layouts,make):
    if (type(previous) is not int or previous!=expected or
            [(n,m) for n,m,s,k in rows]!=[(n,m) for n in layouts for m in make(n)["order"]]):
        raise ValueError("Missing starting spend or incomplete cohort")
    if any(type(k)!=int or not 0<=k<=ARM_CAP or s not in ("active","new","sealed")
           or s=="new" and k for n,m,s,k in rows):
        raise ValueError("Impossible count")
    used=previous+sum(k for n,m,s,k in rows)
    remaining=[r for r in rows if r[2]!="sealed"]
    if (used>limit or remaining and (remaining!=rows[-len(remaining):]
                                  or any(r[2]!="new" for r in remaining[1:]))):
        raise ValueError("Unsettled non-prefix")
    head=remaining[0] if remaining else None
    due=sum(ARM_CAP-k for n,m,s,k in remaining if n==head[0])
    if requested is not None and (not head or head[:2]!=requested or head[3]
          or head[2]!=("active" if worker else "new") or used+due>limit):
        raise RuntimeError("Wrong, spent, duplicate, or insufficiently funded arm")
    return dict(previous=previous,used=used,available=limit-used,required=due,
                sealed=len(rows)-len(remaining),upcoming=head,
                admitted=bool(head and head[2]=="new" and used+due<=limit))


def registered():
    from scripts.flexed_v8_generalization import check
    from scripts.flexed_v8_stage_bank import HISTORY
    code=check(GROUPS)
    seen={read(BASE/("row-cross%02d"%n)/"registration.json")["world"] for n in HISTORY+SOURCES}
    if any(read(BASE/study(n)["id"]/"registration.json")["world"] in seen for n in GROUPS):
        raise ValueError("New development layouts must be independent of all source worlds")
    return code


def allow(cfg,method,*,worker=False):
    if "mission_clock_sha256" in cfg:
        from scripts.flexed_v8_mission_protocol import allow as selected
        return selected(cfg,method,worker=worker)
    if cfg.get("id") in ("row-cross92","row-cross93","row-cross94"):
        from scripts.flexed_v8_split_protocol import allow as selected
        return selected(cfg,method,worker=worker)
    if "choice_bank_sha256" in cfg:
        from scripts.flexed_v8_choice_protocol import allow as selected
        return selected(cfg,method,worker=worker)
    n=int(cfg["id"][-2:])
    if cfg!=study(n):
        raise ValueError("Unexpected comparison")
    registered()
    return admission(reconcile_prior(),list(positions()),(n,method),worker=worker)


if __name__=="__main__":
    from scripts.flexed_v8_generalization import validate
    p=ArgumentParser()
    p.add_argument("mode",choices=("prepare","audit","registered","budget"))
    args=p.parse_args()
    if args.mode!="budget":
        if args.mode=="prepare":
            for n in GROUPS:
                if not path(n).exists():
                    write(path(n),study(n))
        for n in GROUPS:
            cfg=study(n)
            if cfg!=read(path(n)) or validate(cfg)!=n:
                raise ValueError("Changed registration")
            for f in inputs(cfg):
                if not f.is_file():
                    raise ValueError("Missing source "+str(f))
            print(n,cfg["order"],cfg["transfer"]["scene"])
        if args.mode=="registered":
            print("code",registered())
    print(admission(reconcile_prior(),list(positions())))
