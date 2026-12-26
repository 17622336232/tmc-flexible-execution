"""One immutable, pre-decision history per scalar-camera calibration.

Only after the registered pair sweep. The scoring and simulation metadata
are intentionally absent. Keep the output local, publish aggregate support.
"""
from pathlib import Path
from collections import Counter
from scripts.flexed_v8_sensor_trial import ROOT,audit,trial,controls
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write


def build():
    from research.flexed_v8.scalar_history import observe,compile_bank
    reg=read(ROOT/"registration.json")
    checks=audit(reg)
    if len(checks)!=len(reg["jobs"]) or not all(row["complete"] for row in checks):
        raise ValueError("Calibration incomplete. Keep previous policy.")
    events=[]
    for i,job in enumerate(reg["jobs"]):
        call,=lines(ROOT/("q%02d"%i)/"model_calls.jsonl")
        sensor=controls(trial(job["block"]))["inspection"]
        events.append(observe(job,call,sensor))
    return dict(compile_bank(events),contract=reg["version"],source=digest(ROOT/"registration.json"),
                before=reg["before"],budget=reg["cap"],count=len(events))


def checked(path):
    data=read(path)
    if data!=build():
        raise ValueError("Altered camera timing history")
    return data


if __name__=="__main__":
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--create",action="store_true")
    o=p.parse_args()
    if o.create:
        if o.file.exists():
            raise ValueError("This history already exists")
        write(o.file,build())
    data=checked(o.file)
    print("digest",digest(o.file),data["count"],sorted(Counter((r["field"],r["n"],r["status"])
                                                              for r in data["services"]).items()))
