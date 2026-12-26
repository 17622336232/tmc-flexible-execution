"""Match each actual optional departure to the same flight with no early shutter."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
import json

from scripts.flexed_v8_slot_benchmark import (validate,OPTIONAL,design,
                        mission,sources,snapshots,augmented,save,lines)
from scripts.flexed_v8_slot_transfer import panels,Camera,measured


def sample(primary,transfer):
    pop=design()
    for key,v in validate(primary,pop).items():
        n,m,p,a=key
        if a=="broad":
            yield dict(trial="phases",k=-1,n=n,m=m,p=p,record=v,mask_weight=pop[n].count(m))
    recorded=list(panels())
    seen=set()
    for v in transfer:
        if v["arm"]!="broad":
            continue
        i,n,m=v["index"],v["task"],v["mask"]
        if (i,m) in seen or recorded[i]["task"]!=n or not recorded[i]["mask"]:
            raise ValueError("Mismatched transfer")
        seen.add((i,m))
        yield dict(trial="transfer",k=i,n=n,m=m,p="ordinary",record=v,mask_weight=pop[n].count(m))
    if seen!={(i,m) for i,x in enumerate(recorded) if x["mask"] for m in set(pop[x["task"]])}:
        raise ValueError("Missing comparison")


def without(cases):
    clocks=augmented()
    bank=next(iter(snapshots()))[1]
    params={n:sources(n,bank,clocks) for n in OPTIONAL}
    observed=list(panels())
    for r in cases:
        a=r["record"]
        if a["action"]=="wait":
            # No optional launch, so the treatment is literally inactive.
            continue
        camera=Camera
        if r["k"]>=0:
            cell=observed[r["k"]]
            camera=measured(Camera,dict(joint=dict(duration=[cell["seconds"]],write_s=[cell["write_s"]])))
        control=mission(*params[r["n"]],r["m"],r["p"],
                   flags=dict(row_material=True,staged_quotes=True,movement_only=True),
                   impose=True,calendar_class=camera)
        yield dict(trial=r["trial"],index=r["k"],group=r["n"],**control)


def check(cases,off):
    book={(r["trial"],r["index"],r["group"],r["mask"],r["phase"]):r for r in off}
    if len(book)!=len(off):
        raise ValueError("Duplicated intervention")
    for r in cases:
        a=r["record"]
        moved=a["action"]!="wait"
        b=book.pop((r["trial"],r["k"],r["n"],r["m"],r["p"])) if moved else a
        if (a["action"]!=b["action"] or not b["complete"] or a["release"]!=b["release"]
              or a["legs"]!=b["legs"] or b["used"] or a["calls"]!=b["calls"]
              or a["fields"]!=b["fields"] or b["missing"] or b["thin"]):
            raise ValueError(("Changed work outside the shutter",r["n"],r["m"],r["k"]))
        yield dict(test=r["trial"],k=r["k"],task=r["n"],mask=r["m"],phase=r["p"],
                weight=r["mask_weight"],travel=moved,site=a["action"],adopted=a["used"],timely=a["timely"],
                extra_shots=a["shots"]-b["shots"],gain=b["elapsed"]-a["elapsed"],
                exposed_wait=b["wait"]-a["wait"],overrun=(a["clipped"] or b["clipped"]))
    if book:
        raise ValueError("Unmatched controls")


def summarize(items):
    cells=list(panels())
    for trial in ("phases","transfer","as-returned"):
        for n in OPTIONAL:
            rs=[v for v in items if v["test"]==("phases" if trial=="phases" else "transfer")
                 and v["task"]==n and (trial!="as-returned" or v["mask"]==cells[v["k"]]["mask"])]
            if not rs:
                continue
            def avg(field):
                by_layout={}
                for i in {v["k"] for v in rs}:
                    layout=cells[i]["layout"] if i>=0 else 0
                    values=[v[field] for v in rs if v["k"]==i for _ in
                            range(1 if trial=="as-returned" else v["weight"])]
                    by_layout.setdefault(layout,[]).append(mean(values))
                return mean(mean(t) for t in by_layout.values())
            yield dict(test=trial,task=n,cases=len(rs),layouts=len({cells[v["k"]]["layout"]
                       for v in rs}) if trial!="phases" else 0,launched=avg("travel"),
                    adopted=avg("adopted"),timely=avg("timely"),extra_images=avg("extra_shots"),
                    net_shutter_gain=avg("gain"),wait_saved=avg("exposed_wait"),
                    smallest=min(v["gain"] for v in rs),largest=max(v["gain"] for v in rs),
                    expirations=sum(v["overrun"] for v in rs))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("version")
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    path=args.folder/args.version
    cases=list(sample(lines(args.folder/"study01.jsonl"),lines(args.folder/"real01.jsonl")))
    target=path.with_suffix(".jsonl")
    if not args.read:
        with target.open("x") as f:
            for item in without(cases):
                print(json.dumps(item,allow_nan=False),file=f,flush=True)
    pairs=list(check(cases,lines(target)))
    save(path,"SHUTTER",summarize(pairs))
    print(len(cases),"comparisons,",len(lines(target)),"shutter interventions")
