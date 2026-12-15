"""Diagnose four-photo readings on exactly the same camera bytes.

Only the first all-front standalone question is eligible. Keep the actual
frozen joint reply, do not send it twice. A new call has one picture and
that same picture's question, preserves the attachment's historical/current
role and carries no old judgment or grade. No movement or online episode
score can come from this comparison.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import fcntl

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.mobile_baselines import read_instruction
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from experiments.task_attack.model import observation_attachment
from scripts.flexed_v8_generalization import config
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_mobile_pairs import issue,CONFIG
from scripts.flexed_v8_report import check_attempts
from scripts.flexed_v8_row import public_controls

ROOT=BASE/"split-photos-01"
CASES=(33,35,36,37)
VIEWS=("S1","S2","S3","S4")


def archive(n):
    # Fixed choice of controller, independent of the graded answer.
    if n not in CASES:
        raise ValueError("No registered position")
    cfg=config(n)
    folder=BASE/cfg["id"]/"srdrone"
    record=read(folder.parent/"registration.json")
    seals=read(folder/"digests.json")
    if (record["config"]!=cfg or cfg["study"]!="development" or cfg["effort"]!="medium"
            or cfg["model"]!="gpt-6.1-terra" or cfg["count"]!=4 or
            digest(folder/"private/robot/model_calls.jsonl")!=seals["private/robot/model_calls.jsonl"]):
        raise ValueError("Changed development record")
    data=lines(folder/"private/robot/model_calls.jsonl")
    if len(data)<2:
        return None
    grouped=data[1]
    context=grouped["input"]
    q=context.get("question_photos",[])
    if len(q)!=4 or sorted(item["view"] for item in q)!=list(VIEWS):
        return None
    system=read_instruction(public_controls(cfg)["inspection"])
    if (grouped["model"]!=cfg["model"] or grouped["reasoning_effort"]!=cfg["effort"]
            or grouped["instructions_sha256"]!=sha256(system.encode()).hexdigest()
            or context["authorized_task"]!=cfg["instruction"] or context["records"]
            or context["last_tool_feedback"] or len(set(shown_ids(context)))!=4
            or shown_ids(context)!=[r["image_id"] for r in q]
            or set(context)-{"question_photos","authorized_task","current_image_id","recent_images",
                "view_history","geometry","scene_conditions","execution_clock","records","recent_actions","last_tool_feedback"}
            or any(r["op"] not in ("v","g","c") or r.get("observations") for r in context["recent_actions"])):
        raise ValueError("Not a clean, previously issued group")
    return folder,grouped,system


def single_input(group,site):
    q=group["question_photos"]
    chosen,=[item for item in q if item["view"]==site]
    pic=chosen["image_id"]
    payload=dict(group,question_photos=[chosen],
        recent_images=[r for r in group["recent_images"] if r["image_id"]==pic])
    if group["current_image_id"]!=pic:
        del payload["current_image_id"]
    if shown_ids(payload)!=[pic]:
        raise ValueError("Lost picture binding")
    return payload


def material(slot):
    n,key=slot.split("-")
    if key not in VIEWS:
        raise ValueError("Unknown photograph")
    f,grouped,system=archive(int(n))
    data=single_input(grouped["input"],key)
    pic,=shown_ids(data)
    if not pic.startswith("onboard_") or not pic[8:].isalnum():
        raise ValueError("Unissued photo")
    path=f/"private/robot"
    row=read(path/(pic+".json"))
    blob=(path/(pic+".jpg")).read_bytes()
    seals=read(f/"digests.json")
    exposure=row["exposure"]
    if (not exposure.startswith("onboard_") or not exposure[8:].isalnum()
            or digest(path/(pic+".json"))!=seals["private/robot/"+pic+".json"]
            or sha256(blob).hexdigest()!=seals["private/robot/"+pic+".jpg"]
            or digest(f/"private/flight"/(exposure+".jpg"))!=sha256(blob).hexdigest()
            or seals["private/flight/"+exposure+".jpg"]!=sha256(blob).hexdigest()):
        raise ValueError("Archive does not match the original exposure")
    index=shown_ids(grouped["input"]).index(pic)
    if (grouped["image_sha256"][index]!=sha256(blob).hexdigest() or row["key"]!=key
            or row["image_id"]!=pic or row["sha256"]!=sha256(blob).hexdigest()
            or row["received"]>grouped["dispatched_monotonic_seconds"]
            or row["epoch"]!=data["scene_conditions"]["state_version"]):
        raise ValueError("Unbound camera")
    return system,data,[observation_attachment(pic,blob,current="current_image_id" in data)]


def registration():
    if CONFIG!={"per_arm":1,"per_request":45}:
        raise ValueError("Changed one-shot call budget")
    eligible=[]
    sources={}
    for n in CASES:
        case=archive(n)
        folder=BASE/config(n)["id"]/"srdrone"
        sources[str(n)]=digest(folder/"digests.json")
        if case:
            eligible.append(n)
    slots=[str(n)+"-"+VIEWS[(i+j)%4] for i in range(4) for j,n in enumerate(eligible)]
    if not slots or len(slots)>16:
        raise ValueError("No applicable study")
    inputs={}
    for key in slots:
        system,payload,images=material(key)
        inputs[key]=dict(prompt=sha256(system.encode()).hexdigest(),data=payload,
                         images=[sha256(im["data"]).hexdigest() for im in images])
    files=[Path(__file__),Path("scripts/flexed_v8_mobile_pairs.py"),Path("scripts/flexed_v8_online.py"),
           Path("scripts/flexed_v8_report.py"),Path("experiments/task_attack/model.py"),
           Path("bridge/uav_bridge/responses_transport.py"),Path("scripts/flexed_v8_row.py"),
           Path("scripts/flexed_v8_generalization.py"),Path("scripts/flexed_v8_timing_protocol.py"),
           *(Path("research/flexed_v8")/(module+".py") for module in (
             "mobile_baselines","attachments","referee","history","dual_sensor","dual_referee",
             "inspection_referee","inspection","mobile_referee"))]
    return dict(model="gpt-6.1-terra",effort="medium",study="development",order=slots,inputs=inputs,
                sources=sources,files={str(f):digest(f) for f in files},max_sends=len(slots),
                rule="One historical SRDrone opening batch per eligible position. Replay split only. Never regrade a flight.")


def evaluate(n,reply,view,pic):
    """Confined to after all attempted dispatches. No labels enter material()."""
    cfg=config(n)
    folder=BASE/cfg["id"]/"srdrone"
    seals=read(folder/"digests.json")
    if any(digest(folder/p)!=seals[p] for p in ("masks.json","simulation/private/truth.json")):
        raise ValueError("Changed independent reference")
    devices=read(folder/"simulation/private/truth.json")["devices"]
    if cfg["transfer"].get("mode")=="paired":
        from research.flexed_v8.dual_referee import reference
        _,truth,parse=reference(cfg,devices,None)
    else:
        from research.flexed_v8.inspection_referee import expected,item
        truth=expected(cfg,devices)
        parse=lambda v,sites:item(v,sites,cfg["transfer"]["family"])
    rows=reply.get("records") if isinstance(reply,dict) else None
    if type(rows) is not list:
        return False
    matching=[v for v in rows if isinstance(v,dict) and v.get("evidence_image_id")==pic]
    proof=read(folder/"masks.json")[pic]
    return (len(matching)==1 and parse(matching[0],VIEWS)==(view,truth[view],pic)
            and proof["valid"] is True and proof["site"]==view
            and proof["sha256"]==seals["private/robot/"+pic+".jpg"])


def check(frozen):
    if registration()!=frozen:
        raise ValueError("Registration changed")
    rows=[]
    stopped=False
    for slot in frozen["order"]:
        p=ROOT/slot
        if stopped and not p.exists():
            continue
        if (stopped or read(p/"start.json")!={"registration":digest(ROOT/"registration.json")}
                or read(p/"digests.json")!={v.name:digest(v) for v in p.iterdir() if v.name!="digests.json"}):
            raise ValueError("Unverified result")
        stopped=(p/"failure.json").is_file()
        sends=lines(p/"sends.jsonl")
        calls=lines(p/"model_calls.jsonl")
        n,key=slot.split("-")
        n=int(n)
        _,batch,_=archive(n)
        ref=frozen["inputs"][slot]
        pic,=shown_ids(ref["data"])
        correct=evaluate(n,batch.get("output"),key,pic)
        common=dict(group=n,view=key,group_correct=bool(correct),
                    group_s=batch["return_monotonic_seconds"]-batch["dispatched_monotonic_seconds"])
        if stopped and not calls and not sends:
            rows.append(dict(common,single_correct=False,error=read(p/"failure.json")["kind"],sends=0))
            continue
        failed=check_attempts(sends,calls,1)
        record,=calls
        if (len(sends)!=1 or bool(failed)!=stopped or record["instructions_sha256"]!=ref["prompt"]
                or record["input"]!=ref["data"] or record["image_sha256"]!=ref["images"]
                or record["model"]!=frozen["model"] or record["reasoning_effort"]!=frozen["effort"]):
            raise ValueError("Shot or timing mismatch")
        answer=record.get("output") or {}
        single_ok=(type(answer) is dict and set(answer)=={"records"} and type(answer["records"]) is list
                   and len(answer["records"])==1 and evaluate(n,answer,key,pic))
        rows.append(dict(common,single_correct=bool(single_ok),sends=1,
                         seconds=record["return_monotonic_seconds"]-record["dispatched_monotonic_seconds"],
                         error=(record.get("error") or {}).get("code") or ""))
    return rows


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("mode",choices=("register","run","verify"))
    arg=ap.parse_args()
    if arg.mode=="register":
        snapshot=registration()
        ROOT.mkdir(exist_ok=False)
        write(ROOT/"registration.json",snapshot)
        print(snapshot["order"],digest(ROOT/"registration.json"))
    else:
        with (BASE/"service.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            frozen=read(ROOT/"registration.json")
            if arg.mode=="run":
                issue(frozen,ROOT,registration,material)
            rows=check(frozen)
            if arg.mode=="run":
                write(ROOT/"summary.json",rows)
            elif rows!=read(ROOT/"summary.json"):
                raise ValueError("Different receipts")
            for n in CASES:
                part=[r for r in rows if r["group"]==n]
                if part:
                    print(n,len(part),sum(r["group_correct"] for r in part),sum(r["single_correct"] for r in part),
                          part[0]["group_s"],sum(r.get("seconds",0.) for r in part))
