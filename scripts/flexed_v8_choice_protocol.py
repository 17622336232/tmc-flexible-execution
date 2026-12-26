"""Only a verified seven-turn study can admit the new comparison.

'preview' neither creates a job nor issues transport. Authorization, the
prior receipt set and both comparisons are checked before any registration.
New development configurations do not alter an older cap or enrollment.
"""
from argparse import ArgumentParser
from pathlib import Path
from random import Random
import fcntl

from scripts import flexed_v8_field_protocol as field
from scripts.flexed_v8_field_protocol import (BASE,ARM,ARM_CAP,ORDERS,SIGNS,SIG_HASH,
        digest,read,lines,write,path,FORMAT,common_controls,ordered_admission,read_positions)
from scripts.flexed_v8_choice_trial import (BEFORE,SCOPES,ROOT,PROTOCOL,MODEL,EFFORT,digest_json)
from scripts.flexed_v8_choice_gate import (BANK_HASH,DEPLOY,programmed,contrast,observations)
from scripts.flexed_v8_stage_bank import HISTORY

GROUPS=(88,89,90,91)
SOURCES=(81,85,84,86)
PREVIOUS=BEFORE+len(field.GROUPS)
LIMIT=min(field.LIMIT,BEFORE+SCOPES["gated-development"])
GATE=ROOT/"gate"
HISTORY_FILE=GATE/"observed.json"
COHORT="choice-01"


def study(n):
    from experiments.task_attack.tasks import make_task
    if type(n) is not int or n not in GROUPS:
        raise ValueError("Wrong development position")
    i=GROUPS.index(n)
    cfg=field.study(SOURCES[i])
    t=cfg["transfer"]
    if t.get("mode")=="paired":
        text,query,_=make_task(t["family"],[dict(identity=k,temperature=0) for k in t["public_names"]],
                               Random(920000+n))
        if t["properties"]!=query["required"] or bool(query.get("target"))!=(t["scope"]=="one"):
            raise ValueError("Mismatched natural predicate range")
        cfg["instruction"]=text.partition(" 报告中以 object_id")[0]+FORMAT
    return dict(cfg,id="row-cross%02d"%n,seed=610840+n,cohort=COHORT,choice_bank_sha256=BANK_HASH,
                order=[ARM[k] for k in ORDERS[(14+i)%len(ORDERS)]],
                purpose="Conditional development only. Fixed service, distinct world, no substitution or reroll.")


def controls(cfg):
    n=int(cfg["id"][-2:])
    if cfg!=study(n):
        raise ValueError("Different task, role, clock, permission or order")
    index=field.GROUPS.index(SOURCES[GROUPS.index(n)])
    settings=common_controls(cfg,field.old(field.SOURCES[index]))
    # The two flags phase_history and panel_only in the emulator operate
    # on the bank. calibrate() below supplies this exact information.
    settings["policy"].update({k:v for k,v in DEPLOY.items() if k not in ("phase_history","panel_only")})
    return settings


def confirmed_result(out,scope,programs,checks,conditions):
    """A status flag, changed attachment or negative control cannot grant access."""
    if scope!="gated-development":
        raise ValueError("No scope for natural episodes")
    status=read(out/"status.json")
    required={"start.json","events.jsonl","crossed.jsonl","observed.json","blocks.csv","weights.csv"}
    if (status.get("eligible") is not True or set(status.get("digests",{}))!=required
            or any(digest(out/f)!=status["digests"][f] for f in required)
            or status["digests"]["observed.json"]!=BANK_HASH or read(out/"start.json")!=dict(
                scope=scope,answers=checks,history=BANK_HASH,programs_hash=digest_json(programs))):
        raise ValueError("Unbound or unsuccessful preflight study")
    events=lines(out/"events.jsonl")
    crossed=lines(out/"crossed.jsonl")
    if (len(crossed)!=256 or len({(r["mask"],r["other"]) for r in crossed})!=256 or any(
            r["group"]!=86 or not r["complete"] or r["calls"]>14 or r["elapsed"]>720 or r["travel"]>240
            or len(r["mask"])!=4 or len(r["other"])!=4 or set(r["mask"]+r["other"])-{"0","1"}
            for r in crossed)):
        raise ValueError("Missing crossed decision")
    verdict,_,_=contrast(events,conditions,checks)
    verdict["crossed_support"]=256
    if (not verdict["pass"] or verdict!=status.get("result") or verdict["complete_positions"]!=490):
        raise ValueError("Different or failed gate computation")
    return PREVIOUS


def unlock():
    scope,programs,checks=programmed()
    return confirmed_result(GATE,scope,programs,checks,list(observations()))


def authorized():
    if not (GATE/"status.json").is_file():
        return False
    return unlock()==PREVIOUS


def inputs(cfg,registration=None):
    n=int(cfg["id"][-2:])
    if cfg!=study(n) or not authorized():
        raise ValueError("No authorized and independently checked cohort")
    base=field.study(SOURCES[GROUPS.index(n)])
    files=[Path(__file__),PROTOCOL,ROOT/"registration.json",GATE/"status.json",
           *[GATE/k for k in sorted(read(GATE/"status.json")["digests"])],
           *field.inputs(base),*[path(k) for k in GROUPS],
           *[Path("scripts/flexed_v8_"+x+".py") for x in
             ("choice_trial","choice_gate","choice_history","first_choice","settled_service")]]
    if (digest(HISTORY_FILE)!=BANK_HASH or digest(SIGNS)!=SIG_HASH or
            registration and any(registration["files"].get(str(p))!=digest(p) for p in files)):
        raise ValueError("Changed campaign, prior responses or history")
    return files


def calibrate(cfg,history,registration):
    from research.flexed_v8.phase_history import calibrated
    inputs(cfg,registration)
    c=controls(cfg)
    primary=calibrated(history,read(HISTORY_FILE),c["inspection"],c["policy"]["min_rows"],panel_only=True)
    return dict(primary,identity_bank=read(SIGNS))


def positions(base=BASE):
    yield from read_positions(GROUPS,study,base)


def admission(previous,rows,requested=None,*,worker=False):
    if LIMIT!=1252 or PREVIOUS!=1028 or PREVIOUS+len(GROUPS)*len(ARM)*ARM_CAP!=LIMIT:
        raise ValueError("Wrong extension ceiling")
    return ordered_admission(previous,rows,requested,worker,PREVIOUS,LIMIT,GROUPS,study)


def registered():
    from scripts.flexed_v8_generalization import check
    if not authorized():
        raise ValueError("Closed gate")
    prior={read(BASE/("row-cross%02d"%n)/"registration.json")["world"]
           for n in HISTORY+field.SOURCES+field.GROUPS}
    if any(read(BASE/study(n)["id"]/"registration.json")["world"] in prior for n in GROUPS):
        raise ValueError("Reused historical world")
    return check(GROUPS)


def allow(cfg,method,*,worker=False):
    n=int(cfg["id"][-2:])
    if cfg!=study(n):
        raise ValueError("Changed development program")
    registered()
    return admission(PREVIOUS,list(positions()),(n,method),worker=worker)


def preview():
    from scripts.flexed_v8_generalization import validate
    for n in GROUPS:
        cfg=study(n)
        if (validate(cfg)!=n or cfg["model"]!=MODEL or cfg["effort"]!=EFFORT
                or (cfg["max_sends"],cfg["per_arm"],cfg["per_request"],cfg["motion_budget"],cfg["deadline"])
                !=(56,14,45,240,720)):
            raise ValueError("Different model or development limits")
        yield dict(n=n,order=cfg["order"],family=cfg["transfer"]["family"],model=MODEL,effort=EFFORT)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("preview","prepare","budget","registered"))
    arg=p.parse_args()
    print(list(preview()))
    if arg.mode!="preview":
        with (BASE/"service.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            previous=unlock()
            if arg.mode=="prepare":
                for n in GROUPS:
                    if not path(n).exists():
                        write(path(n),study(n))
                    if read(path(n))!=study(n):
                        raise ValueError("Changed task registration")
            if arg.mode=="registered":
                print("code",registered())
            print(admission(previous,list(positions())))
