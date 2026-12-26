"""Read-only audit of the 32 paired layouts and the prior fixed-order ablation."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
from pathlib import Path
from statistics import mean

from research.flexed_v8.referee import read, lines
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_material_protocol import BASE
from scripts.flexed_v8_results_view import families


def capture_pairs(data):
    """Match identical tapes including no-action, prohibited and zero-window cells."""
    def key(r):
        return r["scope"],r["case"],r["seconds"],r["setup"]
    banks={}
    for name in ("full","no-P","no-G","wait"):
        items=[r for r in data if r["mode"]==name]
        banks[name]={key(r):r for r in items}
        if len(banks[name])!=len(items):
            raise ValueError("Duplicate simulated cell")
    if any(set(bank)!=set(banks["full"]) for bank in banks.values()) or len(banks["full"])!=268:
        raise ValueError("Lost one side of a comparison")
    for key,r in banks["full"].items():
        other=banks["no-P"][key]
        if other["P"] or other["calls"]!=r["calls"]:
            raise ValueError("Unmatched service workload")
        wait=other["wait"]-r["wait"]
        motion=r["travel"]-other["travel"]
        photo=.27*(r["shots"]-other["shots"])  # BodyClock in this archived control only
        gain=other["elapsed"]-r["elapsed"]
        if abs(gain-(wait-motion-photo))>3e-6:
            raise ValueError("Time not accounted for")
        cause=("no-window" if r["seconds"]==r["setup"] else "barrier" if r["scope"]==56
               else "attempt" if r["P"] else "other-action")
        standalone=banks["wait"][key]["elapsed"]-banks["no-G"][key]["elapsed"]
        yield dict(scope=key[0],cause=cause,gain=gain,wait=wait,travel=motion,shutter=photo,
                   standalone=standalone,interaction=gain-standalone,
                   overhead=(r["cpu_ms"]-other["cpu_ms"])/1000.)


def decompose(rows):
    for name in ("all","no-window","barrier","eligible","attempt","other-action"):
        part=[r for r in rows if name=="all" or r["cause"]==name or
              (name=="eligible" and r["cause"] in ("attempt","other-action"))]
        yield dict(subset=name,cells=len(part),faster=sum(r["gain"]>1e-5 for r in part),
                   slower=sum(r["gain"]< -1e-5 for r in part),
                   **{t+"_s":round(mean(r[t] for r in part),6) for t in
                      ("wait","travel","shutter","gain","overhead","standalone","interaction")})


def old_sessions():
    groups=families()
    saved={}
    for path in sorted(Path("docs").glob("FLEXED_V8_*LOCAL_MATERIAL.csv")):
        with path.open(newline="") as f:
            for r in DictReader(f):
                k=int(r["group"]),int(r["step"])
                if k in saved:
                    raise ValueError("Repeated evidence")
                saved[k]=r
    for n,(task,block) in groups.items():
        row=block["flexed"]
        folder=BASE/row["group"]/"flexed/private/robot"
        events=lines(folder/"scheduler.jsonl")
        calls=lines(folder/"model_calls.jsonl")
        width=[v for v in events if v.get("stage")=="grouping" and v["event"]=="selection"]
        if len(width)>1 or (width[0]["why"] if width else "none")!=row["width_status"]:
            raise ValueError("Mismatch with original selector")
        complete=Counter()
        seen=set()
        window=[]
        for v in events:
            if v["event"]!="selection" or v.get("stage")!="pending" or n<47 or v["step"] in seen:
                continue
            ask=calls[v["step"]-1]
            photos=ask["input"].get("question_photos",[])
            if len(photos)!=1 or not photos[0]["view"].startswith("S"):
                continue
            seen.add(v["step"])
            if any(k.startswith("P+") for k in v["alternatives"]):
                complete["both"]+=1
                suggestion=v.get("after_local") or {}
                complete["forecast_keep"]+=int(suggestion.get("why")=="preserve")
                complete["forecast_sparse"]+=int(suggestion.get("why")=="no-history-support")
            if (n,v["step"]) not in saved:
                continue
            record=saved[n,v["step"]]
            current=v["incumbent"]
            t=ask["return_monotonic_seconds"]-ask["dispatched_monotonic_seconds"]
            window.append(t-ask["connection_phase_seconds"]["submitted"])
            complete["local"]+=1
            complete["last"]+=int(len(set(current["order"])-set(current["visible"]))==1)
            complete["took"]+=int(record["photo"]=="True")
            complete["used"]+=int(record["strict_use"]=="True")
            complete["early_use"]+=int(record["strict_use"]=="True" and float(record["photo_minus_verdict_s"])<0.)
        yield dict(group=n,task=task,strict=row["passed"],joined=row["delegated"],gate=row["width_status"],
                   group_change=row["width_changed"],first_images=row["first_observed_width"],
                   audited_questions=len(seen),**{k:complete[k] for k in
                   ("both","forecast_keep","forecast_sparse","local","last","took","used","early_use")},
                   mean_local_window_s=round(mean(window),4) if window else "")


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--export",action="store_true")
    args=ap.parse_args()
    old=list(old_sessions())
    rows=list(decompose(list(capture_pairs(read(BASE/"material-01/implicit-01.json")))))
    print(Counter(i["gate"] for i in old))
    print({k:sum(v[k] for v in old) for k in list(old[0])[7:-1]})
    for r in rows:
        print(*r.values())
    if args.export:
        save_table(Path("docs/FLEXED_V8_STAGE_CAUSES.csv"),old)
        save_table(Path("docs/FLEXED_V8_STAGE_COSTS.csv"),rows)
