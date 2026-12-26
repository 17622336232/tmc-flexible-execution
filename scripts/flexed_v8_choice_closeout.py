"""Verify the unsuccessful interface check at its actual code revision.

This is a read-only source for subsequent *offline* studies, with no
transition back to the remote experiment. No simulator can change
the original gate. Public repository files must match all 135 hashes.
"""
from argparse import ArgumentParser
from csv import DictReader
from hashlib import sha256
from pathlib import Path
from statistics import mean
from subprocess import check_output
from scripts.flexed_v8_choice_trial import (GROUPS,ROOT,read,lines,digest,write,digest_json,
                                           decision,audit,BEFORE)

REVISION="872a77c25f45b04cd58cf1c7eec87bf5fbd70f54"
FIXED={"registration.json":"8068204ceaddd0047cc702c81e5c7fd9a00ce41b7dc9cc4b5d9401adcfe472dd",
       "gate/start.json":"096bc93e8f6ab76d0177a886f0e9567a1093f84a941f856ce2c41be8fd030d49",
       "gate/status.json":"0f778f9a206774034f05cda15c377bf478a6739b2e895d9493026ae81a925a04",
       "answers.csv":"3fcfde516ccdecc674f6a138035101f023e543448114519afcae2db64739aa53"}
CLOSED=ROOT/"closeout.json"


def sources(files):
    paths={}
    for name,expected in files.items():
        rel=Path(name).resolve().relative_to(Path.cwd()).as_posix()
        if rel in paths or sha256(check_output(["git","show",REVISION+":"+rel])).hexdigest()!=expected:
            raise ValueError("Changed archival source")
        paths[rel]=expected
    if len(paths)!=135:
        raise ValueError("Unverified build")
    return digest_json(paths)


def programs():
    p={}
    for n in GROUPS:
        rec,=lines(ROOT/("job-%d"%n)/"model_calls.jsonl")
        p[n]=rec["output"]
    return p


def check(verify_commit=False):
    if any(digest(ROOT/f)!=expected for f,expected in FIXED.items()):
        raise ValueError("The first-turn evidence changed")
    ctx=read(ROOT/"gate/start.json")
    status=read(ROOT/"gate/status.json")
    reg,calls,total=audit()
    if (reg["scope"]!=ctx["scope"] or total!=BEFORE+7 or len(calls)!=7
            or not all(v["completed"] and v["attempts"]==1 for v in calls)
            or digest(ROOT/"gate/observed.json")!=ctx["history"]
            or digest_json(programs())!=ctx["programs_hash"]):
        raise ValueError("Entry receipts changed")
    gate=decision(ctx["answers"])
    if status!={"eligible":False,"reason":"insufficient-or-unsupported-offer"} or gate["eligible_for_simulation"]:
        raise ValueError("This report covers only the failed first decision test")
    with (ROOT/"answers.csv").open() as stream:
        rows=list(DictReader(stream))
    for r,u,c in zip(rows,ctx["answers"],calls):
        if dict(r)!={k:str(v) for k,v in u.items() if k!="predicate"} or round(c["seconds"],6)!=u["service_s"]:
            raise ValueError("Changed score or time")
    if len(rows)!=7:
        raise ValueError("Incomplete set")
    if verify_commit:
        sources(reg["files"])
    return dict(version=REVISION,sha256=FIXED,gate=gate,allowed=False,attempts=total-BEFORE,
                total=total,new_episodes=0,
                predicates=[v["predicate"] for v in ctx["answers"]],
                previous_s=round(mean(v["old_service_s"] for v in ctx["answers"]),6),
                measured_s=round(mean(v["service_s"] for v in ctx["answers"]),6),
                seals={n:digest(ROOT/("job-%d"%n)/"sealed.json") for n in GROUPS})


def archived():
    report=check()
    if digest_json(read(CLOSED))!=digest_json(report):
        raise ValueError("The archive no longer agrees with the answer set")
    return programs(),read(ROOT/"gate/start.json")["answers"]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--seal",action="store_true")
    args=p.parse_args()
    outcome=check(verify_commit=True)
    if args.seal:
        from scripts.flexed_v8_choice_gate import programmed,selected
        scope,actual,answers=programmed()
        if actual!=programs() or answers!=read(ROOT/"gate/start.json")["answers"] or selected(answers):
            raise ValueError("Unexpected verdict")
        if CLOSED.exists():
            raise ValueError("Do not overwrite a sealed report")
        write(CLOSED,outcome)
    archived()
    print(digest(CLOSED),outcome["total"],outcome["gate"],outcome["previous_s"],outcome["measured_s"])
