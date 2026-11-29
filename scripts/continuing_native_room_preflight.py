"""Check the common native camera path in two previously exposed ProcTHOR rooms."""
import argparse
from hashlib import sha256
from math import pi
import os
from pathlib import Path
from time import monotonic

from experiments.flexible_execution.adapters.native_room import NativeRoomBackend
from experiments.flexible_execution.public_visual import _house,open_controller
from experiments.flexible_execution.revision_audit import digest,read,save
from research.flexible_scheduling.ordinary_frontier import camera_goals,pose_matches
from scripts.continuing_room_event_calibration import launch_local,prepare


ROOT=Path("outputs/continuing/native-public-preflight-dev01")
SOURCE=Path(__file__).resolve()


def capture(runtime,case,output):
    house,world=_house(Path(runtime["archive"]),case["house"])
    controller=open_controller(house,Path(runtime["build_dir"]),"opengl",os.environ["DISPLAY"],segmentation=True)
    try:
        backend=NativeRoomBackend(controller)
        photo,pose=backend.observe()
        camera={**case,"angle_degrees":90}
        goals=camera_goals(camera,pose["position"],pose["yaw"])
        before=monotonic()
        moved=backend.move(goals["side"])
        turned=monotonic()
        side,geometry=backend.observe()
        acquired=monotonic()
        returned=backend.move(goals["front"])
        finished=monotonic()
        frames={name:sha256(img["data"]).hexdigest() for name,img in (("front",photo),("side",side))}
        checks={
            "side_pose":pose_matches({**moved["position"],"yaw":moved["yaw"]},goals["side"]),
            "camera_pose":pose_matches({**geometry["position"],"yaw":geometry["yaw"]},goals["side"]),
            "return_pose":pose_matches({**returned["position"],"yaw":returned["yaw"]},goals["front"]),
            "distinct_rgb":frames["front"]!=frames["side"],
            "fresh_exposure":side["ros_stamp"]>photo["ros_stamp"],
        }
        save(output,dict(house=case["house"],world=world,checks=checks,photos=frames,
                         turn_s=turned-before,photo_s=acquired-turned,return_s=finished-acquired,new_requests=0))
    finally:
        controller.stop()


def capture_three_headings(runtime,case):
    house,world=_house(Path(runtime["archive"]),case["house"])
    controller=open_controller(house,Path(runtime["build_dir"]),"opengl",os.environ["DISPLAY"])
    try:
        backend=NativeRoomBackend(controller)
        _,anchor=backend.observe()
        goals={name:{**anchor["position"],"yaw":anchor["yaw"]+offset}
               for name,offset in (("front",0),("left",pi/2),("right",-pi/2))}
        site="front"
        def go(target):
            nonlocal site
            via=("front",target) if site!="front" and target!="front" and target!=site else (target,)
            for next_site in via:
                backend.move(goals[next_site])
            site=target
        transitions=[]
        photos={}
        for start in goals:
            for end in goals:
                if start==end:
                    continue
                go(start)
                t0=monotonic()
                go(end)
                t1=monotonic()
                frame,actual=backend.observe()
                t2=monotonic()
                measured={**actual["position"],"yaw":actual["yaw"]}
                if not pose_matches(measured,goals[end]):
                    raise ValueError("A measured observation did not match its registered viewpoint")
                photos.setdefault(end,[]).append(sha256(frame["data"]).hexdigest())
                transitions.append(dict(start=start,end=end,move_s=t1-t0,photo_s=t2-t1))
        go("front")
        returned=backend.snapshot()
        distinct=len({rows[0] for rows in photos.values()})==3
        if not distinct or not pose_matches({**returned["position"],"yaw":returned["yaw"]},goals["front"]):
            raise ValueError("Three-source preflight did not produce distinct evidence and return to anchor")
        save(ROOT/"three_headings.json",dict(house=case["house"],world=world,new_requests=0,
             headings_degrees={"front":0,"left":90,"right":-90},photos=photos,transitions=transitions,
             returned=True,distinct=True))
    finally:
        controller.stop()


def replay_choices():
    from research.flexible_scheduling.event_workflow import indices
    from research.flexible_scheduling.native_joint_execution import NativeJointExecution
    registered=ROOT.parent/"native-shared-source-dev06/registration.json"
    calibration=ROOT.parent/"cross-source-assay-dev02/summary.json"
    case=next(c for c in read(registered)["cases"] if c.get("platform")=="procthor")
    cross=[c["observations"]["joint"]["service_s"] for c in read(calibration)["cases"]]
    actions=[]
    for key,row in read(ROOT/"summary.json")["rooms"].items():
        motion=row["data"]
        for cost in cross:
            prices={k:v for k,v in case["prices"].items() if k!="request_history"}
            prices.update(travel_s=[[0,motion["turn_s"]],[motion["return_s"],0]],
                          photo_s=motion["photo_s"],cross_s=cost)
            for mode in ("joint","generic","strong-prefetch"):
                run=NativeJointExecution(case["instruction"],Path("."),None,mode,prices)
                action,_,info=run.planned({"front":"front"},"front",240)
                words=[run.observer.plan.fields[i].name for _,mask in action.reads for i in indices(mask)]
                actions.append(dict(camera_clock=key,service_s=cost,mode=mode,
                                    move=action.motion,reads=words,expected_s=info["expected_remaining_s"]))
    save(ROOT/"choice_replay.json",dict(new_requests=0,rows=actions,
         interpretation="Controlled history assignments on the fixed room task, no observed timing claim."))
    print([(r["camera_clock"],round(r["service_s"],2),r["mode"],r["reads"]) for r in actions])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--case")
    parser.add_argument("--replay-choices",action="store_true")
    parser.add_argument("--three-headings",action="store_true")
    args=parser.parse_args()
    if args.replay_choices:
        replay_choices()
        return
    cfg,runtime=prepare()
    cases=cfg["cases"]
    ROOT.mkdir(exist_ok=True)
    if args.three_headings:
        case=next(c for c in cases if c["house"]==56)
        if args.case:
            capture_three_headings(runtime,case)
        else:
            proc=launch_local(runtime,case,SOURCE,["--three-headings","--case",case["id"]],ROOT/"three_headings.log")
            if proc.wait()!=0:
                raise RuntimeError("Three-heading native preflight failed")
            print(read(ROOT/"three_headings.json")["transitions"])
        return
    if args.case:
        case=next(c for c in cases if c["id"]==args.case)
        capture(runtime,case,ROOT/(case["id"]+".json"))
        return
    result={}
    for case in cases:
        key=case["id"]
        output=ROOT/(key+".json")
        if not output.exists():
            proc=launch_local(runtime,case,SOURCE,["--case",key],ROOT/(key+".log"))
            if proc.wait()!=0:
                raise RuntimeError("Local public camera preflight did not finish for "+key)
        result[key]=dict(data=read(output),sha256=digest(output))
    save(ROOT/"summary.json",dict(new_requests=0,rooms=result))
    print([(k,all(v["data"]["checks"].values())) for k,v in result.items()])


if __name__=="__main__":
    main()
