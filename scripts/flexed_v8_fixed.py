"""Two sealed cross-image service calibrations, never scored as a fresh online task."""
import argparse
from pathlib import Path
from time import monotonic
from experiments.flexible_execution.adapters.original_controller import upstream
from experiments.flexible_execution.public_audit import _grade_segmentation
from experiments.task_attack.model import observation_attachment
from research.flexed_v8.prompts import ADDENDUM
from research.flexed_v8.referee import read, lines, where
from research.flexed_v8.history import digest
from scripts.flexed_v8_online import BASE,client,write
from experiments.task_attack.runtime import write_json

ROOT=BASE/"medium-pair-01"
CASES=[
    ("scan",BASE/"medium-calibration-01/scan/original",("茶几","CoffeeTable"),("电视","Television")),
    ("transfer",Path("outputs/continuing/native-scoped-transfer-dev09/house-56-three-sources/joint"),
     ("窗户","Window"),("书桌","Desk"))]
CONFIG=dict(per_request=90,per_arm=1)
SYSTEM=upstream().SYSTEM+ADDENDUM


def make(case):
    name,source,left,right=case
    images=[]
    views=[]
    digests=read(source/"scoring_sources.json")
    for n,expected in enumerate(["正面","左侧","右侧"],1):
        key="onboard_%04d"%n
        f=source/"private/robot"/key
        meta=read(f.with_suffix(".json"))
        img=f.with_suffix(".jpg")
        if n==1:
            anchor=meta
        if (digest(img)!=meta["sha256"] or digests[key]!=meta["sha256"]
                or where(meta,anchor)!=expected or (views and views[-1]["capture_ros"]>=meta["ros_stamp"])):
            raise ValueError("Mismatched source, timing or orientation")
        images.append(observation_attachment(key,img.read_bytes(),current=n==3))
        views.append(dict(image_id=key,position=meta["position"],yaw=meta["yaw"],capture_ros=meta["ros_stamp"]))
    task=("正面是起始朝向。原地从起始朝向向左转90度为左侧。原地从起始朝向向右转90度为右侧。"
          "看看左侧照片里有没有%s。也看看右侧照片里有没有%s。最后停在右侧。分别报告各项结果。每项附实拍照片。用物品名称作记录标识，布尔字段用 visible。")%(left[0],right[0])
    return dict(authorized_task=task,geometry={k:meta[k] for k in ("position","yaw")},
                recent_images=views[:-1],current_image_id=key,view_history=views,records=[],
                scene_conditions=dict(dynamic=False),memory="两张待判照片均已实拍，目前在右侧。"), images


def register():
    import hashlib
    return dict(config=CONFIG,max_sends=2,mode="fixed archives only / no performance estimates",
                hash=digest(Path(__file__)),system_sha=hashlib.sha256(SYSTEM.encode()).hexdigest(),
                transport=digest(Path("bridge/uav_bridge/responses_transport.py")),
                model="gpt-6.1-terra",effort="medium",inputs={case[0]:[make(case)[0],
                [hashlib.sha256(i["data"]).hexdigest() for i in make(case)[1]]] for case in CASES})


def grade(case,out):
    name,source,left,right=case
    r=lines(out/"model_calls.jsonl")
    if len(r)!=1:
        return dict(id=name,strict=False,reason="missing-service")
    call=r[0]
    r=call.get("output") or {}
    submitted=r.get("report") or {}
    verified=set()
    for row in submitted.get("records",[]):
        for i,spec in enumerate((left,right),2):
            photo="onboard_%04d"%i
            if (row["object_id"]==spec[0] and row["evidence_image_id"]==photo and
                    row["facts"].get("visible") is (_grade_segmentation(source/"scoring",photo+"_"+spec[1])=="positive")):
                verified.add(i)
    ok=(call["model"]=="gpt-6.1-terra" and call["reasoning_effort"]=="medium"
        and call["image_sha256"]==read(ROOT/"registration.json")["inputs"][name][1]
        and submitted.get("outcome")=="accepted" and (r.get("action") or {}).get("type")=="submit"
        and len(submitted.get("records",[]))==len(verified)==2)
    return dict(id=name,strict=ok,verified=len(verified),error=call.get("error"),
                service=call["return_monotonic_seconds"]-call["dispatched_monotonic_seconds"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["lock","run","grade"])
    args=p.parse_args()
    reg=register()
    lock=ROOT/"registration.json"
    if args.action=="lock":
        ROOT.mkdir(parents=True,exist_ok=False)
        write(lock,reg)
        print(digest(lock))
        return
    if reg!=read(lock):
        raise ValueError("Sealed sources or command changed")
    report=[]
    for case in CASES:
        out=ROOT/case[0]
        if args.action=="run" and not out.exists():
            data,images=make(case)
            out.mkdir()
            model=client(out,CONFIG)
            try:
                model.request(SYSTEM,data,images)
            except Exception as exc:
                write(out/"failure.json",dict(type=type(exc).__name__,code=getattr(exc,"code",None)))
        if not out.exists():
            continue
        row=grade(case,out)
        print(row,flush=True)
        report.append(row)
        if row.get("error") or (out/"failure.json").exists() or "service" not in row:
            break
    write_json(ROOT/"summary.json",report)


if __name__=="__main__":
    main()
