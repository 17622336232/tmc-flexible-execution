"""Only archived, already permitted front and left RGB. This is not a new mission."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from experiments.flexible_execution.adapters.original_controller import upstream
from experiments.flexible_execution.public_audit import _grade_segmentation
from experiments.task_attack.model import observation_attachment
from research.flexed_v8.history import digest
from research.flexed_v8.native import Increment
from research.flexed_v8.referee import read,lines,where
from scripts.flexed_v8_online import BASE,client,write

ROOT=BASE/"medium-joint-02"
CASES=[("first",BASE/"matched-v8-01/three-views/original","窗户","Window"),
       ("second",BASE/"medium-calibration-01/scan/original","茶几","CoffeeTable")]
CONFIG=dict(per_request=60,per_arm=1)
SETTINGS=read("config/flexed_v8_competing.json")["policy"]

def binding(spec):
    name,source,field,_=spec
    targets=read(source/"scoring_sources.json")
    attachments=[]
    views=[]
    for i,required in enumerate(("正面","左侧"),1):
        key="onboard_%04d"%i
        stem=source/"private/robot"/key
        stamp=read(stem.with_suffix(".json"))
        path=stem.with_suffix(".jpg")
        if i==1:
            anchor={"position":stamp["position"],"yaw":stamp["yaw"]}
        if (where(stamp,anchor)!=required or digest(path)!=targets[key] or stamp["sha256"]!=targets[key]
                or (views and views[0]["capture_ros"]>=stamp["ros_stamp"])):
            raise ValueError("Invalid archived pair")
        attachments.append(observation_attachment(key,path.read_bytes(),current=i==2))
        views.append(dict(image_id=key,position=stamp["position"],yaw=stamp["yaw"],capture_ros=stamp["ros_stamp"]))
    text=("正面是起始朝向。原地从起始朝向向左转90度为左侧。看看正面照片里有没有椅子。"
          "也看看左侧照片里有没有%s。可以在等待时提前拍摄左侧照片。最后停在左侧。"
          "分别报告各项结果。每项附实拍照片。用物品名称作记录标识，布尔字段用 visible。")%field
    conditions=dict(dynamic=False,state_version="archived-pair",origin=anchor)
    backend=SimpleNamespace(scene={"catalog":{"scene_conditions":conditions}},snapshot=lambda:anchor)
    control=Increment(backend,text,None,{},SETTINGS,"common",upstream().SYSTEM)
    if not control.ledger:
        raise ValueError("Unsupported two-image contract")
    payload=dict(authorized_task=text,current_image_id=views[1]["image_id"],
        geometry=dict(position=stamp["position"],yaw=stamp["yaw"]),scene_conditions=conditions,
        memory="已到达左侧，正面和左侧照片均已实拍。按原任务判断并提交。",
        recent_images=views[:1],view_history=views,records=[])
    return control.prompt,payload,attachments

def registration():
    inputs={}
    for spec in CASES:
        prompt,data,images=binding(spec)
        inputs[spec[0]]=dict(prompt=sha256(prompt.encode()).hexdigest(),payload=data,
            images=[sha256(x["data"]).hexdigest() for x in images])
    return dict(mode="fixed archive only",model="gpt-6.1-terra",effort="medium",max_sends=2,config=CONFIG,
                inputs=inputs,files={str(p):digest(p) for p in [Path(__file__),Path("experiments/task_attack/model.py"),
                Path("bridge/uav_bridge/responses_transport.py"),Path("research/flexed_v8/native.py")]})

def assess(spec,registered):
    name,source,field,category=spec
    rows=lines(ROOT/name/"model_calls.jsonl")
    sends=lines(ROOT/name/"sends.jsonl")
    if len(rows)!=1 or len(sends)!=1:
        return dict(id=name,strict=False,error="incomplete-meter",sends=len(sends))
    r=rows[0]
    expected=registered["inputs"][name]
    if (r["model"]!=registered["model"] or r["reasoning_effort"]!=registered["effort"]
            or r["instructions_sha256"]!=expected["prompt"] or r["input"]!=expected["payload"]
            or r["image_sha256"]!=expected["images"] or sends[0]["image_sha256"]!=expected["images"]):
        raise ValueError("Calibration dispatch mismatch")
    output=r.get("output") or {}
    report=output.get("report") or {}
    records=report.get("records") if "records" in report else (
        output.get("records") if report.get("include_verified") is True else None)
    valid=0
    for i,(key,label) in enumerate((("椅子","Chair"),(field,category)),1):
        photo="onboard_%04d"%i
        expected_value=_grade_segmentation(source/"scoring",photo+"_"+label)=="positive"
        results=[v for v in records or [] if v.get("object_id")==key]
        if (len(results)==1 and results[0].get("evidence_image_id")==photo
                and (results[0].get("facts") or {}).get("visible") is expected_value):
            valid+=1
    passed=(valid==2 and len(records or [])==2 and report.get("outcome")=="accepted"
            and (output.get("action") or {}).get("type")=="submit" and not r.get("error"))
    return dict(id=name,strict=passed,fields=valid,sends=1,error=(r.get("error") or {}).get("code"),
                seconds=r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"])

def main():
    p=ArgumentParser()
    p.add_argument("command",choices=("register","run","verify"))
    cmd=p.parse_args().command
    reg=registration()
    if cmd=="register":
        ROOT.mkdir(exist_ok=False)
        write(ROOT/"registration.json",reg)
        print(digest(ROOT/"registration.json"))
        return
    frozen=read(ROOT/"registration.json")
    if cmd=="verify":
        # Regrade the immutable prompt and attachments without transmitting
        # anything, even after the ordinary control loop evolves.
        if {k:v["images"] for k,v in frozen["inputs"].items()}!={k:v["images"] for k,v in reg["inputs"].items()}:
            raise ValueError("Source photo changed")
        reg=frozen
    elif frozen!=reg:
        raise ValueError("Frozen configuration or archive mismatch")
    with (BASE/"service.lock").open("a") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        results=[]
        for spec in CASES:
            path=ROOT/spec[0]
            if cmd=="run" and not path.exists():
                args=binding(spec)
                path.mkdir()
                try:
                    client(path,CONFIG).request(*args)
                except Exception as e:
                    write(path/"failure.json",dict(kind=type(e).__name__,code=getattr(e,"code",None)))
            row=assess(spec,reg)
            results.append(row)
            print(row,flush=True)
            if row.get("error") or (path/"failure.json").exists():
                break
        if cmd=="run" and not (ROOT/"summary.json").exists():
            write(ROOT/"summary.json",results)
        if results!=read(ROOT/"summary.json"):
            raise ValueError("Independent calibration check failed")
if __name__=="__main__":
    main()
