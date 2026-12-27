"""One changed staging path after an initial map refusal, without overwriting its record."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import os
from scripts.flexed_v8_factor_clocks import ROOT,rig,validated,EDGES
from scripts.flexed_v8_position_resume import retained
from research.flexed_v8.referee import lines

OFF="08-campus"
HERE=ROOT/"later"
REG=HERE/"registration.json"
PRE="a67ae32f15802da181ee8e2ecad068c1c0341678c1fdf15a7f452c13e4d83d10"
SEAL="1d699ec9d513f0e6e22da4c96518205e194155e7915dd6c96943229d662ecd8c"


def stages():
    policy=Path("docs/FLEXED_V8_FACTOR_SUPPLEMENT.md")
    plan=validated()
    original={}
    for name in plan["order"]:
        home=ROOT/name
        if name==OFF:
            old=retained(home)
            marks=[x["event"] for x in lines(home/"private/robot/flight.jsonl")]
            motion=rig.read(home/"movement.json")
            if (rig.digest(home/"failure.json")!=PRE or marks!=["start","sample_path"] or
                    motion["ok"] or motion["error"]!="VisualGeometryError"):
                raise ValueError("Different first departure")
            original[name]=old
        else:
            check=rig.inspect(home,plan["cases"][name])
            if check!=rig.read(home/"verified.json"):
                raise ValueError("Changed calibration")
            original[name]=check
    if rig.digest(policy)!=SEAL:
        raise ValueError("Changed qualification")
    case=plan["cases"][OFF]
    return dict(calls=0,order=[OFF],cases={OFF:dict(case,route=["S1"]+case["route"])},
              old=original,plan=rig.digest(ROOT/"registration.json"),terms=SEAL,
              worker=rig.digest(Path("scripts/flexed_v8_factor_supplement.py")))


def evidence():
    plan=stages()
    if plan!=rig.read(REG):
        raise ValueError("Changed two-stage assay")
    previous=dict(plan["old"])
    home=HERE/OFF
    if (home/"failure.json").exists():
        retained(home)
        raise ValueError("Insufficient support")
    check=rig.inspect(home,plan["cases"][OFF])
    if check!=rig.read(home/"verified.json"):
        raise ValueError("Changed secondary measurement")
    previous[OFF]=check
    return previous


def extra():
    runs=evidence()
    pool={}
    for n,v in runs.items():
        home=(HERE if n==OFF else ROOT)/n
        keys=[k["key"] for k in lines(home/"private/robot/flight.jsonl") if k["event"]=="move_end"]
        if keys[keys.index("S3")+1:keys.index("D1")+1]!=["via-S1","D1"] or keys[-2:]!=["S1","H"]:
            raise ValueError("Different waypoint or home support")
        pool[n]=dict(calls=0,scene="campus",intervals=[dict(e,kind="move",circuit=1)
             for e in v["legs"] if (e["source"],e["target"]) in EDGES])
    panel=list(rig.independent(pool))
    if len(panel)!=2 or any(p["trips"]!=4 or p["layouts"]!=4 for p in panel):
        raise ValueError("Incomplete directions")
    return panel


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("action",choices=("register","run","verify"))
    action=ap.parse_args().action
    plan=stages()
    if action=="register":
        HERE.mkdir(exist_ok=False)
        rig.write(REG,plan)
        print(rig.digest(REG))
    else:
        if rig.read(REG)!=plan:
            raise ValueError("Plan changed")
        if action=="run":
            if (os.getenv("ROS_MASTER_URI")!="http://127.0.0.1:11962" or
                os.getenv("GAZEBO_MASTER_URI")!="http://127.0.0.1:11963" or
                os.getenv("VLA_MODE")!="gazebo"):
                raise ValueError("Use loopback only")
            with patch.object(rig,"HERE",HERE):
                rig.worker(plan,OFF)
        print(extra())
