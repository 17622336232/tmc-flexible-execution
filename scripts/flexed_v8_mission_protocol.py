"""A fresh, paired development comparison of whole-program scheduling.

The failed preference and split-camera versions remain closed. This controller
keeps the original user-facing grammar, takes a fresh first GPT decision,
and has no 3-image mode, replay transport or hardware endpoint.
"""
from argparse import ArgumentParser
from pathlib import Path
import fcntl
import json
from scripts import flexed_v8_field_protocol as field
from scripts.flexed_v8_field_protocol import BASE,digest,read,write
from scripts.flexed_v8_fast_missions import HOME,TERMS,LOCK,GRID
from scripts.flexed_v8_generalization import ARM,ORDERS,path
from scripts.flexed_v8_split_closeout import CLOSED,archived
from research.flexed_v8.mission_policy import install,dump_data,load_data,role,KEYS

PLACES=(95,96,97)
SOURCES=(83,86,85)
COHORT="mission-03"
PREVIOUS=1076
CAP=1244
EXPERIMENT=HOME/"grid01.jsonl"
OFFLINE="3e104d9f2027ce07fa8ceae177c7cad7057b2d2565813a42733feb4c200523b9"
PACK=HOME/"outbound-policy.json"
PACK_HASH="1b90d2b0842600f37c41118c6048891470a38ebed99a3aefc86470e989cc79c2"
READY=HOME/"approved-setup.json"
HANDOFF=HOME/"installation.json"
GRID_BUILD="02c9172804d7a91d33e49d3d427f624d17ca50192b49e9cd380b9e16d94ff85d"
WITH_LOADER="cef58c9e23d3cc595e1bdc092ef72db28558728a2f4e9d0527aa20b9dc9488a0"


def study(i):
    if type(i) is not int or i not in PLACES:
        raise ValueError("Not a mission layout")
    k=PLACES.index(i)
    original=field.study(SOURCES[k])
    return dict(original,id="row-cross%02d"%i,seed=610840+i,cohort=COHORT,
        order=[ARM[j] for j in ORDERS[(14+k)%len(ORDERS)]],mission_clock_sha256=PACK_HASH,
        purpose="Fresh full-task comparison. Fixed V8 scheduling with admitted readers only.")


def base(cfg):
    i=int(cfg["id"][-2:])
    if cfg!=study(i):
        raise ValueError("Unregistered task or authority")
    return field.study(SOURCES[PLACES.index(i)])


def controls(cfg):
    source=base(cfg)
    ix=field.GROUPS.index(int(source["id"][-2:]))
    settings=field.common_controls(cfg,field.old(field.SOURCES[ix]))
    if settings!=field.controls(source):
        raise ValueError("The original task protocol must be preserved")
    return settings


def prepare_history():
    """Only signed prior layout data. Never open a new flight directory."""
    from scripts.flexed_v8_connected import trained,filled
    from scripts.flexed_v8_custody_prior import observations
    f=filled()
    caps={k:f[3][k] for k in KEYS}
    data=dict(base=trained(87)[0],details=f[2],capabilities=caps,populations={})
    for n in field.GROUPS:
        common=field.controls(field.study(n))
        rec=observations(common["inspection"],87)
        if data["populations"].setdefault(role(common),rec)!=rec:
            raise ValueError("Incompatible empirical measurements")
    if not PACK.exists():
        write(PACK,dump_data(data))
    if load_data(read(PACK))!=data:
        raise ValueError("Lossy or changed controller package")
    return digest(PACK)


def bind(cfg,method,settings,prior):
    base(cfg)
    if digest(PACK)!=PACK_HASH or settings!=controls(cfg):
        raise ValueError("Changed installed policy")
    return install(cfg["instruction"],method,settings,prior,load_data(read(PACK)))


def audit_policy():
    from scripts.flexed_v8_integrated import parameters
    from scripts.flexed_v8_live_slots import mission_costs,prior
    table=parameters(87)
    raw=load_data(read(PACK))
    checks=0
    for n in field.GROUPS:
        cfg,entries,*_=table[n]
        current=field.controls(cfg)
        h=field.calibrate(cfg,mission_costs(cfg,prior(n-7,read(field.BANK))),None)
        for m in ARM:
            item=install(cfg["instruction"],m,current,h,raw)
            live=entries[m]
            if (item.method!=m or item.settings!=live.settings or
                    m!="original" and item.history!=live.history or
                    m=="original" and (item.history is not h or item.settings is not current)):
                raise ValueError("Offline to native mismatch %s %s"%(n,m))
            checks+=1
    return checks


def checked():
    from scripts.flexed_v8_fast_missions import shared,lines,identity,cache_key,controls as verify
    if (digest(TERMS)!=LOCK or digest(PACK)!=PACK_HASH or digest(EXPERIMENT)!=OFFLINE or
            archived()["total"]!=PREVIOUS):
        raise ValueError("Previous development not sealed")
    data=lines(EXPERIMENT)
    # The JSON loader was added after the event grid. It has no actuator.
    if cache_key()!=WITH_LOADER or any(v["build"]!=GRID_BUILD for v in data):
        raise ValueError("Different event or deployment code")
    book=shared()[0]
    windows=list(verify(data,schedule=lambda:tuple(book)))
    if (len(book)!=490 or len(data)!=len(book) or any(not v["complete"] or
            v["width"] not in (1,4) or v["actual_requests"] or v["missing"] or v["thin"] for v in data)
            or any(r["without_overrun"]>1 for r in windows)
            or not any(v["width"]!=book[identity(v)]["width"] for v in data)):
        raise ValueError("Insufficient offline coverage")
    return dict(base=digest(CLOSED),version=COHORT,history=PACK_HASH,cutoff=87,
        tasks=len(field.GROUPS),scenarios=len(data),offline=OFFLINE,terms=LOCK,
        closures=audit_policy(),total=PREVIOUS,ceiling=CAP)


def inputs(cfg,registration=None):
    files=[Path(__file__),Path("scripts/flexed_v8_fast_missions.py"),TERMS,
           Path("scripts/flexed_v8_split_closeout.py"),CLOSED,READY,PACK,EXPERIMENT,
           *field.inputs(base(cfg)),*[path(i) for i in PLACES]]
    if (digest(PACK)!=PACK_HASH or digest(EXPERIMENT)!=OFFLINE or digest(TERMS)!=LOCK or
            read(READY)!=dict(base=digest(CLOSED),version=COHORT,history=PACK_HASH,cutoff=87,
            tasks=7,scenarios=490,offline=OFFLINE,terms=LOCK,closures=28,total=PREVIOUS,ceiling=CAP)):
        raise ValueError("Unapproved controller")
    if registration and any(registration["files"].get(str(p))!=digest(p) for p in files):
        raise ValueError("Frozen input mismatch")
    return files


def calibrate(cfg,history,registration):
    inputs(cfg,registration)
    h=field.calibrate(base(cfg),history,None)
    # The old unconditioned single-pass survey used a separate bank.
    # Its instrument is not one of the admissible comparisons here.
    h.pop("probe_blocks",None)
    h["stage_bank"]=read(field.BANK)
    return h


def positions(folder=BASE):
    return field.read_positions(PLACES,study,folder)


def admission(rows,requested=None,*,worker=False):
    if CAP!=PREVIOUS+len(PLACES)*len(ARM)*field.ARM_CAP or CAP>field.LIMIT:
        raise ValueError("Unfunded cohort")
    return field.ordered_admission(PREVIOUS,rows,requested,worker,PREVIOUS,CAP,PLACES,study)


def registered():
    from scripts.flexed_v8_generalization import check
    from scripts.flexed_v8_entry_pace import FULL
    code=check(PLACES)
    document=read(HANDOFF)
    if (document["code"]!=code or document["pack"]!=PACK_HASH or
            document["layouts"]!=list(PLACES) or document["arms"]!=12):
        raise ValueError("Deployment did not match the tested loading boundary")
    old={read(BASE/("row-cross%02d"%n)/"registration.json")["world"] for n in FULL}
    for n in PLACES:
        reg=read(BASE/study(n)["id"]/"registration.json")
        if reg["world"] in old:
            raise ValueError("A historical layout is not a new place")
        old.add(reg["world"])
    return True


def inspect_worker():
    """Compare the actual registered native worker to the table fed to trial()."""
    from scripts.flexed_v8_row import registration,controller_inputs
    from scripts.flexed_v8_integrated import parameters
    from scripts.flexed_v8_generalization import code_id
    from research.flexed_v8.scalar_read import shape
    from research.flexed_v8.inspection import Inspection
    table=parameters(87)
    manifests=[]
    checks=[]
    if read(READY)!=checked():
        raise ValueError("Changed development admission")
    for n,k in zip(PLACES,SOURCES):
        cfg=study(n)
        if cfg!=read(path(n)):
            raise ValueError("Changed configuration")
        reg=registration(path(n),cfg)
        manifests.append(reg)
        for m in ARM:
            h,e=controller_inputs(reg,m)
            reference=table[k][1][m]
            if (e.method!=m or e.history is not h or reference.settings!=e.settings or
                    m!="original" and reference.history!=h or
                    m=="original" and (e.settings!=controls(cfg) or e.evidence)):
                raise ValueError("Native worker configuration differs from the event controller")
            scope=e.settings["timing_scope"]
            s=e.settings["inspection"]
            flags=e.settings["policy"]
            use=tuple(key for key in ("S1","D1") if isinstance(s,Inspection)
                        and flags.get("scalar_camera") and shape(s,s.name(key)) in flags["scalar_shapes"])
            if (use!=(("D1",) if k==83 and m!="original" else ())
                    or flags.get("split_survey") or flags.get("width_preference")
                    or scope.camera!=s or cfg["instruction"]!=table[k][0]["instruction"]):
                raise ValueError("Changed reader or delegation")
            checks.append([n,m,list(use)])
    proof=dict(code=code_id(manifests),arms=len(checks),checked=checks,grid=GRID_BUILD,
               pack=PACK_HASH,layouts=list(PLACES),loaded=WITH_LOADER)
    if not HANDOFF.exists():
        write(HANDOFF,proof)
    if read(HANDOFF)!=proof:
        raise ValueError("Cannot modify a prepared experiment")
    return proof


def blocked_prior():
    if any((BASE/("row-cross%02d"%n)/arm).exists() for n in range(88,95) for arm in ARM):
        raise ValueError("Another development position was started")
    if archived()["total"]!=PREVIOUS:
        raise ValueError("Wrong previous spend")


def allow(cfg,method,*,worker=False):
    base(cfg)
    blocked_prior()
    registered()
    return admission(list(positions()),(int(cfg["id"][-2:]),method),worker=worker)


def prepare():
    with (BASE/"service.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        blocked_prior()
        tag=prepare_history()
        if tag!=PACK_HASH:
            raise ValueError("Freeze the approved timing pack first")
        check=checked()
        if not READY.exists():
            write(READY,check)
        if read(READY)!=check:
            raise ValueError("Prior eligibility changed")
        for n in PLACES:
            target=path(n)
            if not target.exists():
                write(target,study(n))
            controls(read(target))
            inputs(read(target))
        print(check)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("prepare","budget","registered","audit","install"))
    args=p.parse_args()
    if args.mode=="prepare":
        prepare()
    elif args.mode=="install":
        print(inspect_worker())
    elif args.mode=="audit":
        print(checked())
    else:
        blocked_prior()
        if args.mode=="registered":
            registered()
        print(admission(list(positions())))
