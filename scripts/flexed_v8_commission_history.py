"""Verify the sealed, paired-role measurements. Expose durations only."""
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_online import BASE
from scripts.flexed_v8_report import check_attempts

ROOT=BASE/"cross-role-01"
EXPORT="a2f68cae979f5fbdfea1625f34432675057ab9ce1b7ecdb2be6682ab55d4b07f"


def inputs():
    return [Path("scripts/flexed_v8_commission_history.py"),ROOT/"costs.json",
            ROOT/"registration.json",ROOT/"summary.json",*sorted(ROOT.glob("*/digests.json"))]


def checked():
    if digest(ROOT/"costs.json")!=EXPORT:
        raise ValueError("Changed role export")
    saved=read(ROOT/"costs.json")
    order=read(ROOT/"registration.json")["order"]
    rows=read(ROOT/"summary.json")
    if (saved["registration"]!=digest(ROOT/"registration.json") or saved["summary"]!=digest(ROOT/"summary.json")
            or len(order)!=8 or [r["slot"] for r in rows]!=order
            or set(order)!={str(i)+"-"+role for i in range(1,5) for role in ("control","read")}
            or saved["pairs"]!=[digest(ROOT/k/"digests.json") for k in order]):
        raise ValueError("Changed matched design or source")
    times=[]
    for r in rows:
        key=r["slot"]
        folder=ROOT/key
        if read(folder/"digests.json")!={p.name:digest(p) for p in folder.iterdir() if p.name!="digests.json"}:
            raise ValueError("Changed role receipts")
        sends,calls=lines(folder/"sends.jsonl"),lines(folder/"model_calls.jsonl")
        if (len(sends)!=1 or len(calls)!=1 or check_attempts(sends,calls,1)
                or r["correct"] is not True or r["error"] or r["sends"]!=1):
            raise ValueError("Unsupported decision role")
        t=calls[0]["return_monotonic_seconds"]-calls[0]["dispatched_monotonic_seconds"]
        if not 0<t<=45 or t!=r["seconds"] or len(calls[0]["image_sha256"])!=1:
            raise ValueError("Wrong service or exposure")
        if key.endswith("-read"):
            times.append(dict(role="S",n=1,status="complete",duration=t,block="role"+key[0]))
    if saved["mobile"]!=times:
        raise ValueError("Inconsistent cost history")
    return times
