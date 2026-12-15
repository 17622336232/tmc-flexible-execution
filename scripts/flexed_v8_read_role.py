"""Paired single-frame decision-cost check on existing simulation calibration images.

No reflight or new mission grade. Same simulated posture, task and exact
photo and data in both questions. Only the already deployed role changes.
Does not reinterpret any old work offer as permission for delegated reads.
"""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
from pathlib import Path

from experiments.flexible_execution.adapters.original_controller import upstream
from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit
from scripts.flexed_v8_mobile_pairs import issue,CONFIG
from scripts.flexed_v8_report import check_attempts
from scripts.flexed_v8_row import public_controls
from scripts.flexed_v8_survey_calibration import case,material as calibrated,SITES

ROOT=BASE/"cross-role-01"
SLOTS=("1-control","1-read","2-read","2-control","3-read","3-control","4-control","4-read")
GROUPS=(1,2,3,4,5,6,7,8,9,10,12,13)


def compare_archive():
    """Match tasks and all actually delivered questions. Never pair by winner.

    Grouping by the original call avoids counting a multi-photo question
    multiple times. Repeated comparisons can share a receipt or a layout.
    """
    from research.flexed_v8.attachments import shown_ids
    pairs=[]
    for n in GROUPS:
        f=BASE/("row-cross%02d"%n)
        cfg=read(f/"registration.json")["config"]
        arms={}
        for name in cfg["order"]:
            ep=f/name
            report=audit(ep,cfg)
            proof=read(ep/"grade.json")["evidence"]
            calls=lines(ep/"private/robot/model_calls.jsonl")
            witnesses={}
            for key,link in proof.items():
                j=link["call"]
                c=calls[j-1]
                ids=shown_ids(c["input"])
                witnesses.setdefault(j,{})[key]=c["image_sha256"][ids.index(link["source"])]
            arms[name]={}
            for j,v in witnesses.items():
                k=tuple(sorted(v))
                phases=report["jobs"][j-1]
                job=calls[j-1]
                arms[name][k]=dict(positions=v,images=job["image_sha256"],role=phases["role"],
                    seconds=job["return_monotonic_seconds"]-job["dispatched_monotonic_seconds"],
                    strict=report["passed"])
        for a in ("original","flexed"):
            for b in ("srdrone","typefly"):
                for keys,source in arms[a].items():
                    other=arms[b].get(keys)
                    if (not other or source["role"] not in ("move","record") or other["role"]!="read"):
                        continue
                    pairs.append(dict(group=n,left=a,right=b,points=keys,
                        same_targets=source["positions"]==other["positions"],
                        same_images=source["images"]==other["images"],
                        both_completed=source["strict"] and other["strict"],
                        counts=[len(v["images"]) for v in (source,other)],
                        duration_s=[v["seconds"] for v in (source,other)]))
    return pairs


def task(n):
    if n not in (1,2,3,4):
        raise ValueError("Unregistered calibration image")
    return Path("config/flexed_v8_cross_%d.json"%(12 if n%2 else 13))


def material(slot):
    if slot not in SLOTS:
        raise ValueError("Unexpected position")
    index,role=slot.split("-")
    n=int(index)
    folder,_=case(n)
    cfg=read(task(n))
    reg=read(folder/"registration.json")
    if (reg["sends"] or cfg["transfer"]["scope"]!="one" or cfg["seed"]==reg["settings"]["seed"]
            or cfg["study"]!="development" or cfg["effort"]!="medium" or cfg["model"]!="gpt-6.1-terra"):
        raise ValueError("Restricted to the prior simulated camera fixtures")
    # The previous calibrated() verifier checks exposure, independent
    # geometry, actual camera digest and the predetermined site rotation.
    _,src,images=calibrated(index+"-1")
    photo,=src["question_photos"]
    k=photo["view"]
    robot=folder/"simulation/private/robot"
    meta=read(robot/(photo["image_id"]+".json"))
    start=lines(robot/"flight.jsonl")[0]
    if k!=SITES[n-1] or meta["epoch"]!=start["epoch"] or len(images)!=1:
        raise ValueError("Missing authorized exposure")
    schema=public_controls(cfg)["inspection"]
    scope={name:v for name,v in start["goals"].items() if name in (*SITES,"H")}
    if set(scope)!={*SITES,"H"}:
        raise ValueError("Bad public pose list")
    shot=dict(image_id=photo["image_id"],view=k,position=meta["position"],yaw=meta["yaw"],
              capture_ros=meta["ros_stamp"])
    # A constructed, same empty public memory at the camera. No orchestration,
    # private simulator state, previous target answer or hidden position.
    data=dict(authorized_task=cfg["instruction"],current_image_id=photo["image_id"],
        recent_images=[],view_history=[shot],question_photos=[photo],
        geometry=dict(position=meta["position"],yaw=meta["yaw"],station=k),
        scene_conditions=dict(service_poses=scope,capability=schema.card(),dynamic=False),
        records=[],memory="",recent_actions=[],last_tool_feedback=None,
        execution_clock=dict(elapsed_seconds=20.,remaining_seconds=700.))
    control=role=="control"
    prompt=upstream().SYSTEM+"\n"+schema.offer() if control else (
        "只用 question_photos 及所附图片回答，返回一个 JSON。"+schema.query())
    # Verify the two exact system prompts were really used in the existing
    # inspection. This check uses only an earlier prompt digest.
    baseline=BASE/cfg["id"]/("flexed" if control else "srdrone")/"private/robot/model_calls.jsonl"
    if lines(baseline)[1]["instructions_sha256"]!=sha256(prompt.encode()).hexdigest():
        raise ValueError("The intended embedded role was not used")
    return prompt,data,images


def registration():
    files=[Path(__file__),Path("scripts/flexed_v8_survey_calibration.py"),Path("scripts/flexed_v8_row.py"),
           Path("scripts/flexed_v8_mobile_pairs.py"),Path("scripts/flexed_v8_report.py"),
           Path("scripts/flexed_v8_online.py"),Path("experiments/task_attack/model.py"),
           Path("research/flexed_v8/target_scope.py"),Path("research/flexed_v8/target_referee.py"),
           Path("experiments/flexible_execution/adapters/original_controller.py"),
           Path("bridge/uav_bridge/responses_transport.py")]
    inputs={}
    for n in range(1,5):
        f,_=case(n)
        files.extend([task(n),f/"registration.json",f/"survey-gates-01.json",
                      f/"simulation/private/truth.json",f/"simulation/private/robot/flight.jsonl"])
    for slot in SLOTS:
        prompt,data,images=material(slot)
        inputs[slot]=dict(prompt=sha256(prompt.encode()).hexdigest(),data=data,
                          images=[sha256(v["data"]).hexdigest() for v in images])
    for n in "1234":
        a,b=[inputs[n+"-"+q] for q in ("control","read")]
        if a["prompt"]==b["prompt"] or a["data"]!=b["data"] or a["images"]!=b["images"]:
            raise ValueError("Pair does not isolate role")
    if CONFIG!={"per_arm":1,"per_request":45}:
        raise ValueError("Frozen per-position cap changed")
    return dict(inputs=inputs,files={str(f):digest(f) for f in files},order=list(SLOTS),model="gpt-6.1-terra",
        effort="medium",config=CONFIG,max_sends=8,study="development",
        scope="One exact calibration frame per pair. Rotate order. No motion, role costs only.",
        rule="Retain all. Require all scheduled reads correct before considering a later controlled delegation.")


def judge(n,answer,data):
    """Truth is used only here, after the answer, never to choose a frame."""
    from research.flexed_v8.target_referee import named_reference,named_item
    f,_=case(n)
    cfg=read(task(n))
    devices=read(f/"simulation/private/truth.json")["devices"]
    expected=named_reference(cfg,devices)
    site=SITES[n-1]
    truth=expected.get(site)
    if not truth:
        truth=tuple(sorted(dict(asset_id=devices[n-1]["identity"],selected=False).items()))
    pic=data["current_image_id"]
    rows=answer.get("records") if isinstance(answer,dict) else None
    item=(named_item(rows[0],SITES,cfg["transfer"]["family"],linked={pic:dict(key=site,valid=True)})
          if isinstance(rows,list) and len(rows)==1 else None)
    return dict(hit=site in expected,correct=item==(site,truth,pic))


def check(frozen):
    if frozen!=registration():
        raise ValueError("Role check or source changed")
    rows=[]
    stopped=False
    for slot in SLOTS:
        p=ROOT/slot
        if stopped and not p.exists():
            continue
        if (stopped or read(p/"start.json")!={"registration":digest(ROOT/"registration.json")}
                or read(p/"digests.json")!={f.name:digest(f) for f in p.iterdir() if f.name!="digests.json"}):
            raise ValueError("Inconsistent slot")
        stopped=(p/"failure.json").is_file()
        sends,calls=lines(p/"sends.jsonl"),lines(p/"model_calls.jsonl")
        if stopped and not calls and not sends:
            rows.append(dict(slot=slot,correct=False,error=read(p/"failure.json")["kind"],sends=0))
            continue
        failed=check_attempts(sends,calls,1)
        record,=calls
        ref=frozen["inputs"][slot]
        if (len(sends)!=1 or bool(failed)!=stopped or record["instructions_sha256"]!=ref["prompt"]
                or record["input"]!=ref["data"] or record["image_sha256"]!=ref["images"]):
            raise ValueError("Request mismatch")
        result=judge(int(slot[0]),record.get("output"),record["input"])
        rows.append(dict(slot=slot,**result,sends=1,seconds=record["return_monotonic_seconds"]-
                         record["dispatched_monotonic_seconds"],error=(record.get("error") or {}).get("code")))
    return rows


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("action",choices=("archive","register","run","verify"))
    action=p.parse_args().action
    if action=="archive":
        pairs=compare_archive()
        print(len(pairs),"same targets",sum(q["same_targets"] for q in pairs),
              "same images",sum(q["same_images"] for q in pairs),
              "same width",sum(q["counts"][0]==q["counts"][1] for q in pairs))
    elif action=="register":
        f=registration()
        ROOT.mkdir()
        write(ROOT/"registration.json",f)
        print(f["order"],digest(ROOT/"registration.json"))
    else:
        with (BASE/"service.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            frozen=read(ROOT/"registration.json")
            if action=="run":
                issue(frozen,ROOT,registration,material)
            result=check(frozen)
            if action=="run":
                write(ROOT/"summary.json",result)
            elif result!=read(ROOT/"summary.json"):
                raise ValueError("Summary mismatch")
            for v in result:
                print(v)
