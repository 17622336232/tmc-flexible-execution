"""Metered one-turn probe on the original inputs. No trial or transport retries.

'preview' verifies inputs without creating jobs or contacting a service.
A document is not permission. Register only the scope obtained from the
user. A changed registration, file, send count or prompt blocks dispatch.
"""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
from math import isfinite
from pathlib import Path

from experiments.task_attack.model import observation_attachment
from scripts.flexed_v8_first_choice import (VERSION,ROOT,BASE,BEFORE,MODEL,EFFORT,GROUPS,CLOSE_HASH,
                    settled,confirmed,inputs,context,decision,digest,read,lines,digest_json)
from scripts.flexed_v8_field_protocol import LIMIT
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_cohort_report import save_table

SCOPES={"first-only":7,"gated-development":231}
PROTOCOL=Path("docs/FLEXED_V8_CHOICE_PROTOCOL.md")
FILES=(PROTOCOL,Path(__file__),Path("scripts/flexed_v8_first_choice.py"),
       Path("scripts/flexed_v8_online.py"),Path("experiments/task_attack/model.py"),
       Path("bridge/uav_bridge/responses_transport.py"),Path("experiments/flexible_execution/request_budget.py"),
       Path("experiments/flexible_execution/adapters/original_controller.py"),
       Path("scripts/flexed_v8_field_protocol.py"),Path("scripts/flexed_v8_material_ablation.py"),
       Path("scripts/flexed_v8_preference_control.py"),Path("scripts/flexed_v8_width_control.py"),
       Path("scripts/flexed_v8_width_distribution.py"),Path("scripts/flexed_v8_choice_history.py"),
       Path("scripts/flexed_v8_choice_gate.py"),Path("scripts/flexed_v8_stage_bank.py"),
       Path("scripts/flexed_v8_body_history.py"),Path("scripts/flexed_v8_stage_control.py"),
       Path("scripts/flexed_v8_program_control.py"),Path("scripts/flexed_v8_scalar_control.py"),
       Path("scripts/flexed_v8_generalization.py"),Path("scripts/flexed_v8_material_protocol.py"),
       Path("scripts/flexed_v8_row.py"),Path("scripts/flexed_v8_joint_protocol.py"),
       Path("scripts/flexed_v8_timing_protocol.py"),Path("experiments/task_attack/tasks.py"),
       Path("scripts/flexed_v8_sensor_projection.py"),Path("scripts/flexed_v8_field_report.py"),
       Path("scripts/flexed_v8_choice_protocol.py"),Path("scripts/flexed_v8_mobile_resume.py"),
       Path("scripts/flexed_v8_settled_service.py"))


def fixed_context():
    from scripts.flexed_v8_choice_history import snapshots
    from scripts.flexed_v8_choice_gate import study,prior,archive,observations,SOURCES
    from scripts.flexed_v8_material_protocol import mission_costs
    bank=list(snapshots())[-1][1]
    histories={n:mission_costs(study(n),prior(s,bank)) for n,s in zip(GROUPS,SOURCES)}
    return dict(motion=digest_json(list(archive())),conditions=digest_json(list(observations())),
                history=digest_json(histories),camera=digest_json(bank))


def proposal(scope):
    if scope not in SCOPES or BEFORE+SCOPES[scope]>LIMIT:
        raise ValueError("Scope unavailable")
    settled()
    jobs=[inputs(n)[0] for n in GROUPS]
    files=FILES+tuple(sorted(Path("research/flexed_v8").glob("*.py")))
    return dict(version=VERSION,scope=scope,previous=BEFORE,limit=LIMIT,
                additional=SCOPES[scope],before_digest=CLOSE_HASH,model=MODEL,effort=EFFORT,
                per_request=45,per_entry=1,files={str(p):digest(p) for p in files},jobs=jobs,
                inputs=fixed_context())


def validate(job,sends,calls):
    """Count the reservation even when the call fails or the output is invalid."""
    if len(sends)>1 or len(calls)>1:
        raise ValueError("Multiple attempts at one position")
    if sends:
        s,=sends
        if (s["reservation"]!=1 or s["limit"]!=1 or s["model"]!=MODEL or
            s["reasoning_effort"]!=EFFORT or s["image_sha256"]!=[job["picture"]]):
            raise ValueError("Wrong reservation")
    if not sends or not calls:
        return dict(attempts=int(bool(sends or calls)),completed=False,reason="missing-transport-record",
                    uncertain=bool(calls and not sends))
    c,=calls
    if (c.get("logical_job_attempt")!=1 or c.get("role")!="robot" or c.get("model")!=MODEL
            or c.get("reasoning_effort")!=EFFORT or c.get("effective_timeout_seconds")!=45
            or c.get("input")!=job["data"] or c["image_sha256"]!=[job["picture"]]
            or c.get("instructions_sha256")!=sha256(job["prompt"].encode()).hexdigest()
            or c.get("experiment")!="flexed-v8-simulation"):
        raise ValueError("Response not bound to the registered command")
    elapsed=c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"]
    if not isfinite(elapsed) or elapsed<0:
        raise ValueError("Invalid service clock")
    ok=not c.get("error") and elapsed<=45. and isinstance(c.get("output"),dict)
    return dict(attempts=1,completed=ok,reason="" if ok else "unsuccessful-service",seconds=elapsed)


def receipt(ep,reg_id,job):
    start=read(ep/"start.json")
    if start!=dict(registration=reg_id,job=digest_json(job)):
        raise ValueError("Position not in this study")
    send=ep/"sends.jsonl"
    call=ep/"model_calls.jsonl"
    result=validate(job,lines(send),lines(call))
    return dict(result,files={p.name:digest(p) for p in (ep/"start.json",send,call) if p.is_file()})


def audit(root=ROOT,*,fresh=False):
    p=root/"registration.json"
    reg=read(p)
    if (reg.get("scope") not in SCOPES or reg["additional"]!=SCOPES[reg["scope"]]
            or reg["version"]!=VERSION or reg["limit"]!=LIMIT or reg["previous"]!=BEFORE
            or reg["before_digest"]!=CLOSE_HASH or reg["model"]!=MODEL or reg["effort"]!=EFFORT
            or reg["per_request"]!=45 or reg["per_entry"]!=1
            or [q["group"] for q in reg["jobs"]]!=list(GROUPS)):
        raise ValueError("Changed campaign")
    if fresh and reg!=proposal(reg["scope"]):
        raise ValueError("Registration no longer reproducible")
    directories={d.name for d in root.iterdir() if d.is_dir() and d.name.startswith("job-")}
    if directories-{"job-%d"%n for n in GROUPS}:
        raise ValueError("Unlisted job")
    positions=[]
    for job in reg["jobs"]:
        ep=root/("job-%d"%job["group"])
        if not ep.exists():
            continue
        if (len(positions)>=len(GROUPS) or job["group"]!=GROUPS[len(positions)]
                or not (ep/"sealed.json").is_file() or any(not v["completed"] for v in positions)):
            raise ValueError("Unsettled, failed or non-prefix request. Do not reissue.")
        review=receipt(ep,digest(p),job)
        if read(ep/"sealed.json")!=review:
            raise ValueError("Changed attempt")
        positions.append(review)
    count=BEFORE+sum(v["attempts"] for v in positions)
    if count>min(LIMIT,BEFORE+len(GROUPS)):
        raise ValueError("Exceeded first-turn limit")
    return reg,positions,count


def register(scope):
    record=proposal(scope)
    ROOT.mkdir(exist_ok=False)
    write(ROOT/"registration.json",record)
    return len(record["jobs"])


def dispatch(authorized_scope):
    from scripts.flexed_v8_online import client
    reg,rows,used=audit(fresh=True)
    if (reg["scope"]!=authorized_scope or any(not r["completed"] for r in rows)
            or len(rows)==len(GROUPS) or used!=BEFORE+len(rows)):
        raise ValueError("Wrong scope, completed or stopped")
    for job in reg["jobs"][len(rows):]:
        if used>=min(BEFORE+len(GROUPS),LIMIT):
            raise ValueError("Budget exhausted")
        n=job["group"]
        current,picture=inputs(n)
        blob=picture.read_bytes()
        if (current!=job or sha256(blob).hexdigest()!=job["picture"]
                or any(digest(Path(k))!=v for k,v in reg["files"].items())):
            raise ValueError("Registered source changed")
        attachment=observation_attachment(job["data"]["current_image_id"],blob,current=True)
        ep=ROOT/("job-%d"%n)
        controller=client(ep,dict(per_request=45,per_arm=1))
        ep.mkdir(exist_ok=False)
        identifier=digest(ROOT/"registration.json")
        if reg!=read(ROOT/"registration.json"):
            raise ValueError("Changed protocol before send")
        write(ep/"start.json",dict(registration=identifier,job=digest_json(job)))
        print("First turn",n,"reserved ceiling",used+1,flush=True)
        try:
            controller.request(job["prompt"],job["data"],[attachment],attempt_limit=1)
        finally:
            sealed=receipt(ep,identifier,job)
            write(ep/"sealed.json",sealed)
        if not sealed["completed"]:
            raise ValueError("Stopped at failed attempt")
        used+=sealed["attempts"]
    return audit(fresh=True)[2]


def score(root=ROOT):
    reg,rows,_=audit(root,fresh=True)
    if len(rows)!=len(GROUPS) or any(not v["completed"] for v in rows):
        raise ValueError("No complete set of initial decisions")
    for job,item in zip(reg["jobs"],rows):
        n=job["group"]
        initial,_=confirmed(n)
        answer,=lines(root/("job-%d"%n)/"model_calls.jsonl")
        proposal_data=context(n,initial,changed=True,reply=answer["output"])
        yield dict(proposal_data,service_s=round(item["seconds"],6),
                   old_service_s=round(initial["return_monotonic_seconds"]-initial["dispatched_monotonic_seconds"],6))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("preview","register","run","audit","score"))
    p.add_argument("--authorized-scope",choices=tuple(SCOPES))
    p.add_argument("--table",type=Path)
    args=p.parse_args()
    if args.mode=="preview":
        print("Inputs verified",len(proposal("first-only")["jobs"]),"no dispatch")
    elif args.mode=="audit":
        _,positions,total=audit()
        print("Sealed",len(positions),"completed",sum(v["completed"] for v in positions),"cumulative",total)
    elif args.mode=="score":
        records=list(score())
        print(decision(records))
        if args.table:
            save_table(args.table,records)
    else:
        if args.authorized_scope is None:
            p.error("The exact user-authorized scope must be supplied")
        with (BASE/"service.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.mode=="register":
                print("Registered",register(args.authorized_scope))
            else:
                print("Cumulative",dispatch(args.authorized_scope))
