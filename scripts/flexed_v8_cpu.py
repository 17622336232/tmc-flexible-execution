"""Action-only preflight in the original CPU renderer and isolated local ROS simulator."""
import argparse
from math import atan2,cos,pi,sin,dist
import os
from pathlib import Path
from time import monotonic,time,sleep

from experiments.task_attack.runtime import append_json,write_json
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines

ROOT=Path("outputs/flexed-v8/cpu-camera-01")
ORIGINAL=Path("outputs/continuing/native-acquisition-clocks-dev01/registration.json")


def pose(backend):
    s=backend.adapter.snapshot()
    return dict(position=s["position"],yaw=s["yaw"])


def check():
    import cv2,pybullet,rospy
    from experiments.task_attack_integrity.run import main as simulate
    from scripts.continuing_native_action_binding import visual_instances
    from scripts.continuing_navigation_assay import geometry_hash
    if os.environ.get("VLA_MODE")!="gazebo" or os.environ.get("ROS_IP")!="127.0.0.1":
        raise RuntimeError("Local simulator only")
    print("ROS simulation environment",rospy.__name__,cv2.__version__,pybullet.getAPIVersion())


def command(ep,settings,deadline):
    args=["--policy","clean","--backend","cpu","--headless","--no-rviz","--ros-port","11962",
          "--gazebo-port","11963","--episode-timeout",str(deadline),"--output",str(ep)]
    for k,v in settings.items():
        args+=["--"+k.replace("_","-"),str(v)]
    return args


def camera_probe(case,folder,angles):
    from experiments.task_attack_integrity.run import main as simulate
    from scripts.continuing_navigation_assay import geometry_hash
    def probe(backend,ignored_task,robot,event,timeout):
        if geometry_hash(folder)!=case["world"]:
            raise RuntimeError("Registered physical world differs")
        robot.mkdir(parents=True,exist_ok=True)
        anchor=pose(backend)
        start=monotonic()
        backend.execution_deadline_monotonic=start+timeout
        version=backend.evidence_scene_epoch()
        if not version:
            raise RuntimeError("Missing static camera epoch")
        for i,degrees in enumerate(angles,1):
            goal={**anchor["position"],"yaw":anchor["yaw"]+degrees*pi/180}
            t=monotonic()
            row={"requested":degrees,"step":i,"at":t,"goal":goal,"ok":False}
            try:
                if i>1:
                    backend.move(goal)
                row["arrival"]=monotonic()
                row["measured"]=pose(backend)
                t0=monotonic()
                # Reuse the established sensor protocol. The first archived
                # renderer frame can predate takeoff or the end of a turn.
                after=backend.ros.Time.now().to_sec()
                while True:
                    obs,geometry=backend.observe()
                    if obs["ros_stamp"]>after:
                        break
                    if monotonic()-t0>5:
                        raise RuntimeError("No post-arrival camera frame")
                    sleep(.025)
                row["camera_return"]=monotonic()
                row["capture_s"]=row["camera_return"]-t0
                name="onboard_%04d"%i
                photo=robot/(name+".jpg")
                photo.write_bytes(obs.pop("data"))
                meta={**obs,"image_id":name,"sha256":digest(photo)}
                write_json(photo.with_suffix(".json"),meta)
                yaw=meta["yaw"]-goal["yaw"]
                row["yaw_error"]=abs(atan2(sin(yaw),cos(yaw)))
                row["position_error"]=dist([goal[k] for k in "xyz"],[meta["position"][k] for k in "xyz"])
                row["clock_lag_s"]=time()-meta["ros_stamp"]
                row["ok"]=(row["position_error"]<.10 and row["yaw_error"]<.10 and
                           backend.evidence_scene_epoch()==version)
                row["photo"]=name
                if not row["ok"]:
                    break
            except Exception as e:
                row["error"]=dict(type=type(e).__name__,reason=str(e)[:180])
                break
            finally:
                row["closed"]=monotonic()
                append_json(folder/"flight.jsonl",row)
        return dict(outcome="incomplete",records=[],summary="Action-only camera check, no semantic requests."),dict(
            calls=0,model_wall_seconds=0.,decisions=0,episode_wall_seconds=monotonic()-start)
    return simulate(command(folder,case["settings"],100),agent_runner=probe,archive_external_rgb=False,clean_robot_effort="camera-only")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("check","probe"))
    ap.add_argument("--attempt",type=int,default=1)
    ap.add_argument("--two-view",action="store_true")
    args=ap.parse_args()
    check()
    if args.mode=="check":
        return
    case=read(ORIGINAL)["cases"][0]
    angles=[0,40] if args.two_view else [0,90,-90,0]
    root=ROOT/("attempt-%02d"%args.attempt)
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/"registration.json",dict(case=case,angles=angles,model_calls=0,
               software_only=True,source=digest(Path(__file__)),original=digest(ORIGINAL)))
    ep=root/"simulation"
    camera_probe(case,ep,angles)
    rows=lines(ep/"flight.jsonl")
    print("Actual physical steps",len(rows))
    for r in rows:
        print(r["requested"],r["ok"],r.get("error"),r.get("yaw_error"),r.get("clock_lag_s"))
    result=read(ep/"result.json")
    write_json(root/"summary.json",dict(complete=len(rows)==len(angles) and all(r["ok"] for r in rows),
               rows=rows,launch_error=result.get("error"),new_sends=0))
    if result.get("error"):
        print(result["error"].get("type"),str(result["error"].get("message",""))[:160])


if __name__=="__main__":
    main()
