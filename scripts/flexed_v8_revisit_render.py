"""Fresh local RGB observations of previously used development houses.

Headless software rendering. The camera never supplies segmentation to
the robot, and there is no service client in this process.
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys
from time import monotonic

from experiments.flexible_execution.adapters.native_room import NativeRoomBackend
from experiments.flexible_execution.public_visual import _house,open_controller
from experiments.task_attack.runtime import write_json
from research.flexed_v8.evidence import HEADINGS,heading
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.continuing_room_study import worker_command

RUNTIME=Path("outputs/public-visual/validation-pilot-v1/pilot_manifest.json")


def house(n):
    if n not in (29,56):
        raise ValueError("Only archived development houses are in scope")
    r=read(RUNTIME)["runtime"]
    world,signature=_house(Path(r["archive"]),n)
    if not Path(r["unity_executable"]).is_file():
        raise FileNotFoundError("Missing local build")
    sim=open_controller(world,Path(r["build_dir"]),"opengl",os.environ["DISPLAY"],segmentation=True,timeout=65)
    return sim,signature


def capture(n,path):
    from math import pi
    folder=path/str(n)
    folder.mkdir(exist_ok=False)
    sim,key=house(n)
    try:
        b=NativeRoomBackend(sim)
        root=folder/"private/robot"
        root.mkdir(parents=True)
        result=[]
        for i,v in enumerate(("正面","左侧","右侧","左侧","正面")):
            stamp=monotonic()
            if i:
                b.move(dict(**b.anchor["position"],yaw=b.anchor["yaw"]+HEADINGS[v]*pi/2))
            here=monotonic()
            o,_=b.observe()
            taken=monotonic()
            if heading(o["yaw"],b.anchor["yaw"])!=v or not here<=o["ros_stamp"]<=taken:
                raise ValueError("Stale exposure or unmeasured movement")
            img="onboard_%04d"%(i+1)
            frame=root/(img+".jpg")
            frame.write_bytes(o.pop("data"))
            record=dict(o,sha256=digest(frame),image_id=img)
            write_json(root/(img+".json"),record)
            result.append(dict(view=v,signature=record["sha256"],move=here-stamp,photo=taken-here))
        write_json(folder/"observations.json",dict(archive=key,sequence=result))
        print("house",n,len(result),"return",result[0]["signature"]==result[-1]["signature"],
              "recheck",result[1]["signature"]==result[3]["signature"],flush=True)
    finally:
        sim.stop()


def dispatch(module,location,*extra):
    cmd,env=worker_command(read(RUNTIME)["runtime"],{"id":"revisit"},"no-service",False,location)
    cmd=cmd[:cmd.index(sys.executable)+1]+["-m",module,str(location),"--worker",*extra]
    # No API keys or model account environment is needed by the simulator.
    keys=("HOME","XDG_CACHE_HOME","XDG_CONFIG_HOME","XDG_RUNTIME_DIR","LANG","LC_ALL","PATH",
          "PYTHONPATH","LIBGL_ALWAYS_SOFTWARE","GALLIUM_DRIVER","LP_NUM_THREADS","FLEXED_PYTHON310",
          "OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","TMPDIR")
    env={k:env[k] for k in keys if k in env}
    subprocess.run(cmd,env=env,check=True,timeout=1500)


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("location",type=Path)
    a.add_argument("--worker",action="store_true")
    args=a.parse_args()
    if args.worker:
        for n in (56,29):
            capture(n,args.location)
    else:
        args.location.mkdir(parents=True,exist_ok=False)
        dispatch("scripts.flexed_v8_revisit_render",args.location)
