"""A single, blocked multi-task development cohort. No model or simulation calls.

Cross 20..27 use a balanced four-sequence design within the four mandatory
cases, and the same design for the two stop searches and two gated controls.
World layout is unavailable here. The config is reconstructed on each launch.
"""
from argparse import ArgumentParser
from pathlib import Path
from random import Random

from experiments.task_attack.tasks import SCENES,make_task
from research.flexed_v8.referee import read
from research.flexed_v8.history import digest
from scripts.flexed_v8_diagnostics import write

ARM=("original","srdrone","typefly","flexed")
ORDERS=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
CASES=(("parking",0),("locate_order",1),("local",2),("large_inventory",3),
       ("locate_access",0),("global",3),("blocked_exit",2),("order_check",1))
GROUPS=tuple(range(20,20+len(CASES)))
PRIOR=Path("outputs/flexed-v8/plan-origin-01/timings.json")
EXPECTED="e8e57b21fd07f3f8ee8a3a9be151b8c58bb2603d0d77c6593060e83c400eb53f"
STUDY="role-and-continuation-01"
TRANSFER=(("clear_exit",0),("minimum",1),("local",2),("shortage",3))
FOLLOW_UP=tuple(range(28,28+len(TRANSFER)))
STAGED="separate-authority-01"
TWO_VIEWS=("fire_safety","fire_and_access","locate_extinguisher")
PAIRED=tuple(range(32,32+len(TWO_VIEWS)))
PAIR_HASH="535e268aae779448088b6b090366af2560f71a27c7071d1241a6631ad30c4188"
SOURCE_HASH="16c92fa03583fe50f9ad76bb8e59cf826cc72fa4028d73a569af5337c463d811"


def path(n):
    return Path("config/flexed_v8_cross_%02d.json"%n)


def shared():
    return [Path(__file__),PRIOR,Path("scripts/flexed_v8_plan_origin.py"),
            Path("experiments/task_attack/tasks.py"),Path("experiments/task_attack/evaluate.py"),
            Path("scripts/flexed_v8_cross.py"),Path("scripts/flexed_v8_mobile_analysis.py"),
            Path("scripts/flexed_v8_survey_calibration.py"),Path("scripts/flexed_v8_commission_history.py"),
            Path("scripts/flexed_v8_decision_clocks.py"),Path("scripts/flexed_v8_cross_photos.py"),
            Path("scripts/continuing_sensor_visibility.py"),Path("scripts/continuing_crossworld_views.py"),
            *[path(n) for n in (2,4,5,14,16,18)],*[path(n) for n in GROUPS]]


def paired(n):
    # Remaining unmodified non-cabinet requests, selected by missing
    # task coverage before inspecting any layout or model response.
    ix=PAIRED.index(n)
    family=TWO_VIEWS[ix]
    names=sorted(read(path(14))["transfer"]["public_names"])
    statement,spec,_=make_task(family,[dict(identity=k,temperature=0) for k in names],
                               Random(920000+n))
    cfg=read(path(18))
    for key in ("read_clock_sha256","decision_clock_sha256","whole_clock_sha256"):
        cfg.pop(key,None)
    return dict(cfg,cohort="two-source-01",id="row-cross%02d"%n,seed=610840+n,
                order=[ARM[i] for i in ORDERS[ix]],probe_clock_sha256=EXPECTED,
                pair_clock_sha256=PAIR_HASH,
                purpose="Remaining campus tasks. Either view first, both views for matches. No in-cohort changes.",
                instruction=statement.partition(" 报告中以 object_id")[0],
                transfer=dict(scene=SCENES[family],mode="paired",family=family,
                              properties=spec["required"],public_names=names,
                              scope="one" if spec.get("target") else "all"))


def config(n):
    if n in (95,96,97):
        from scripts.flexed_v8_mission_protocol import study
        return study(n)
    if n in range(92,95):
        from scripts.flexed_v8_split_protocol import study
        return study(n)
    if n in range(88,92):
        from scripts.flexed_v8_choice_protocol import study
        return study(n)
    if 81<=n<=87:
        from scripts.flexed_v8_field_protocol import study
        return study(n)
    if 39<=n<=80:
        from scripts.flexed_v8_material_protocol import trial
        return trial(n)
    if 35<=n<=38:
        from scripts.flexed_v8_timing_protocol import trial
        return trial(n)
    if n in PAIRED:
        return paired(n)
    if n not in GROUPS+FOLLOW_UP:
        raise ValueError("Outside this cohort")
    later=n in FOLLOW_UP
    family,index=TRANSFER[n-FOLLOW_UP[0]] if later else CASES[n-GROUPS[0]]
    common=read(path(18))
    template=read(path({"local":2,"global":4,"minimum":3}.get(family,18)))
    cfg=dict(template,cohort=STUDY,id="row-cross%02d"%n,seed=610840+n,
             order=[ARM[i] for i in ORDERS[index]],probe_clock_sha256=EXPECTED,
             purpose="Fixed multi-task development. New layout and new replies. No adaptation between missions.")
    if later:
        cfg.update(cohort=STAGED,stage_history_sha256=SOURCE_HASH,
                   purpose="Separate preference, independent survey, released checks and completion. No mid-cohort change.")
        if family in ("local","minimum"):
            cfg.update(transfer=dict(cfg["transfer"],max_surveys=4),
                       whole_clock_sha256=read(path(4))["whole_clock_sha256"])
    if family in ("local","global","minimum"):
        return cfg
    scene=SCENES[family]
    prior=read(path(14 if scene=="campus" else 16))["transfer"]
    names=prior["public_names"]
    # Public names, reference quantities and requested target are generated
    # independently of permutations, observed counts and on-board images.
    quantities=Random(910000+n).sample([1,2,3,4],4)
    source=[dict(identity=k,temperature=0,order_count=v) for k,v in zip(names,quantities)]
    instruction,spec,_=make_task(family,source,Random(920000+n))
    cfg["instruction"]=instruction.partition(" 报告中以 object_id")[0]
    props=[k for k in spec["required"] if k!="color"]
    sensor=dict(mode="survey",scene=scene,family=family,properties=props,subject=prior["subject"],
                reference="from_photo",public_names=names,explicit_choice=True)
    if "color" in spec["required"]:
        optical=read(path(5))["transfer"]
        sensor.update(color_when=optical["color_when"],subject=optical["subject"])
    if spec.get("target"):
        sensor["scope"]="one"
        if "order_count" in props:
            sensor["provided_counts"]=dict(zip(names,quantities))
    else:
        sensor.update(scope="all",first_turn_filter=True)
    return dict(cfg,transfer=sensor,decision_clock_sha256=common["decision_clock_sha256"],
                read_clock_sha256=common["read_clock_sha256"])


def validate(cfg):
    n=int(cfg["id"][-2:])
    if cfg!=config(n):
        raise ValueError("Different user task, limits or protocol")
    from scripts.flexed_v8_row import public_controls
    controls=public_controls(cfg)
    if any(k in controls for k in ("family","seed","cohort","purpose","id","order","target","tests")):
        raise ValueError("Design entered the robot")
    if cfg["transfer"].get("mode") in ("survey","paired"):
        inst=controls["inspection"]
        if inst.single_target!=(cfg["transfer"]["scope"]=="one"):
            raise ValueError("Wrong public task scope")
    return n


def code_id(manifests):
    import json
    from hashlib import sha256
    codes=[{k:v for k,v in r["files"].items() if k.endswith((".py",".sh"))} for r in manifests]
    if not codes or any(codes[0]!=c for c in codes):
        raise ValueError("Different execution snapshots")
    return sha256(json.dumps(codes[0],sort_keys=True).encode()).hexdigest()


def check(group_ids=GROUPS):
    regs=[]
    for n in group_ids:
        cfg=read(path(n))
        validate(cfg)
        reg=read(PRIOR.parents[1]/cfg["id"]/"registration.json")
        if reg["config"]!=cfg or any(digest(Path(k))!=d for k,d in reg["files"].items()):
            raise ValueError("Not the frozen files")
        regs.append(reg)
    if len({r["world"] for r in regs})!=len(regs):
        raise ValueError("Duplicate simulation")
    return code_id(regs)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=("new","verify","registered"))
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument("--follow-up",action="store_true")
    selection.add_argument("--paired",action="store_true")
    selection.add_argument("--timing",action="store_true")
    opt=parser.parse_args()
    selected=PAIRED if opt.paired else (FOLLOW_UP if opt.follow_up else GROUPS)
    if opt.timing:
        from scripts.flexed_v8_timing_protocol import PROSPECTIVE
        selected=PROSPECTIVE
    if opt.mode=="registered":
        print(check(selected))
    else:
        for i in selected:
            if opt.mode=="new":
                write(path(i),config(i))
            case=read(path(i))
            validate(case)
            print(case["id"],case["transfer"]["family"],case["order"])
