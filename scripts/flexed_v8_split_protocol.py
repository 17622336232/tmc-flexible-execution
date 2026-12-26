"""Gated fresh four-way development on the registered three places."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
from scripts import flexed_v8_field_protocol as field
from scripts.flexed_v8_split_trial import (BASE,PLACES,PREVIOUS,CAP,SENSORS,ROOT,
                                           digest,read,write,PROTOCOL,MODEL,EFFORT)
from scripts.flexed_v8_split_gate import GATE,confirmed,QUALITY,FILES
from scripts.flexed_v8_split_rehearsal import policy
from scripts.flexed_v8_split_calibration import FROZEN,install
from scripts.flexed_v8_generalization import path,ARM,ORDERS
from scripts.flexed_v8_stage_bank import HISTORY

SOURCES=(82,85,83)
COHORT="split-survey-01"
CLOSED=GATE/"decision.json"
SPENT=PREVIOUS+SENSORS


def choose(i):
    if type(i) is not int or i not in PLACES:
        raise ValueError("Different version or non-enrolled layout")
    k=PLACES.index(i)
    prior=field.study(SOURCES[k])
    return dict(prior,id="row-cross%02d"%i,seed=610840+i,cohort=COHORT,
                order=[ARM[v] for v in ORDERS[(14+k)%len(ORDERS)]],
                purpose="Prospectively gated development. Only approved camera shapes. No reissues.")


def unlocked():
    result=confirmed()
    if (result["eligible"] is not True or not result["approved"] or
            result["compared"]!=1600*len(read(GATE/"start.json")["roles"])):
        raise ValueError("No qualified role or changed qualification")
    return result


def study(i):
    cfg=choose(i)
    if not CLOSED.exists():
        raise ValueError("The fixed-photo and execution checks have not closed")
    result=read(CLOSED)
    if (not result.get("eligible") or not result.get("approved") or
            not set(result["approved"])<={"cracked","blocked"}):
        raise ValueError("No cleared development task")
    return dict(cfg,split_status_sha256=digest(CLOSED))


def original(cfg):
    n=int(cfg["id"][-2:])
    if cfg!=study(n):
        raise ValueError("Different task or controller")
    return field.study(SOURCES[PLACES.index(n)])


def controls(cfg):
    base=original(cfg)
    i=field.GROUPS.index(int(base["id"][-2:]))
    ctrl=field.common_controls(cfg,field.old(field.SOURCES[i]))
    sensor=ctrl["inspection"]
    if sensor.first in read(CLOSED)["approved"]:
        ctrl["policy"].update(policy(sensor,"policy"))
    return ctrl


def inputs(cfg,registration=None):
    base=original(cfg)
    result=unlocked()
    files=list(dict.fromkeys([Path(__file__),*FILES,ROOT/"registration.json",FROZEN,
           QUALITY,ROOT/"accuracy.csv",ROOT/"remaining/start.json",CLOSED,
           *[GATE/name for name in sorted(result["files"])],
           *field.inputs(base),*[path(i) for i in PLACES]]))
    if registration is not None and any(registration["files"].get(str(p))!=digest(p) for p in files):
        raise ValueError("Changed frozen files")
    return files


def calibrate(cfg,history,registration):
    inputs(cfg,registration)
    base=original(cfg)
    h=field.calibrate(base,history,None)
    c=controls(cfg)
    return install(h,read(FROZEN),c["inspection"]) if c["policy"].get("split_survey") else h


def positions(base=BASE):
    yield from field.read_positions(PLACES,study,base)


def admission(rows,requested=None,*,worker=False):
    if SPENT!=1076 or CAP!=1244 or SPENT+len(PLACES)*len(ARM)*field.ARM_CAP!=CAP or CAP>field.LIMIT:
        raise ValueError("Inconsistent cap")
    return field.ordered_admission(SPENT,rows,requested,worker,SPENT,CAP,PLACES,choose)


def registered():
    from scripts.flexed_v8_generalization import check
    unlocked()
    old={read(BASE/("row-cross%02d"%n)/"registration.json")["world"]
           for n in HISTORY+field.SOURCES+field.GROUPS}
    if any(read(BASE/study(n)["id"]/"registration.json")["world"] in old for n in PLACES):
        raise ValueError("Previously used development world")
    return check(PLACES)


def allow(cfg,method,*,worker=False):
    original(cfg)
    registered()
    return admission(list(positions()),(int(cfg["id"][-2:]),method),worker=worker)


def preview():
    for n in PLACES:
        cfg=choose(n)
        if (cfg["model"]!=MODEL or cfg["effort"]!=EFFORT or "choice_bank_sha256" in cfg or
              (cfg["max_sends"],cfg["per_arm"],cfg["per_request"],cfg["motion_budget"],cfg["deadline"])
                !=(56,14,45,240,720) or set(cfg["order"])!=set(ARM) or len(cfg["order"])!=4):
            raise ValueError("Inconsistent model or scope")
        yield dict(n=n,order=cfg["order"],family=cfg["transfer"]["family"])


if __name__=="__main__":
    from scripts.flexed_v8_generalization import validate
    p=ArgumentParser()
    p.add_argument("mode",choices=("preview","prepare","audit","registered"))
    opt=p.parse_args()
    print(list(preview()))
    if opt.mode!="preview":
        with (BASE/"service.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            print(unlocked())
            if opt.mode=="prepare":
                for n in PLACES:
                    cfg=study(n)
                    if validate(cfg)!=n:
                        raise ValueError("Failed validation")
                    if not path(n).exists():
                        write(path(n),cfg)
                    if read(path(n))!=cfg:
                        raise ValueError("Different frozen layout")
            if opt.mode=="registered":
                print("code",registered())
            print(admission(list(positions())))
