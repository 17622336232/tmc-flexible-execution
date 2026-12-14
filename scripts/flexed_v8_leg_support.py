"""Prequential price check on ALL long D to D moves. Never use labels.

Freeze before an entire development layout, then score its whole directed
transfers (not intermediate stops). Pressure observations remain separate,
are never appended and cannot be used in ordinary price estimates.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

from research.flexed_v8.history import digest
from research.flexed_v8.mobile import Costs,distance
from research.flexed_v8.referee import read,lines
from research.flexed_v8.leg_transfer import estimate
from scripts.flexed_v8_release_order import legs,profile
from scripts.flexed_v8_row_history import flight_history
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_packet_replay import verified


def errors(rows):
    out=dict(attempts=len(rows),failed=sum(not r["completed"] for r in rows),
             layouts=len({r["group"] for r in rows}),predictions={})
    for label in ("exact_max","travel","via","shifted","stress"):
        sample=[r for r in rows if r["completed"] and r[label] is not None]
        residual=[r[label]-r["actual"] for r in sample]
        out["predictions"][label]=dict(n=len(residual),groups=len({r["group"] for r in sample}),
                short=sum(x<0 for x in residual),worst_s=min(residual,default=None),
                mae_s=mean(map(abs,residual)) if residual else None)
    return out


def compare_layout(files,label,h,opt):
    """Spend no observations from this new layout on forecasting."""
    observed=[]
    for ep,f in files:
        goals=lines(f)[0]["goals"]
        sites=tuple(k for k in goals if k.startswith("S"))
        costs=Costs(goals,dict(h,leg_span=opt["leg_span"]))
        for _,a,b,t,ok in legs(f,label)[0]:
            if a[0]!="D" or b[0]!="D" or distance(goals[a],goals[b])<=opt["leg_span"]:
                continue
            info=estimate(a,b,sites,goals,h,opt) or {}
            tag=a+">"+b
            seen=h["release_routes"].get(str(len(sites)),{}).get(tag,{})
            observed.append(dict(group=label,method=ep.name,leg=tag,completed=ok,
                actual=t,exact_max=seen.get("max") if not seen.get("failed") else None,
                travel=costs.travel(a,b),via=info.get("via_s"),shifted=info.get("translated_s"),
                stress=info.get("stress_s"),support=info))
    return observed


def audit(last,pressure,cfg):
    if last<1 or cfg["study"]!="development":
        raise ValueError("Development only")
    opt=cfg["policy"]
    origin=BASE/"row-history-01.json"
    h=read(origin)
    routes=defaultdict(list)
    h["release_routes"]={}
    ordinary=[]
    stress=[]
    seals={str(origin):digest(origin)}
    if any("row-dev" in p or "row-pressure" in p for p in h["sources"]):
        raise ValueError("Contaminated initial profile")
    for kind,number in [("row-dev",last),("row-pressure",pressure)]:
        for number_in_kind in range(1,number+1):
            label=kind+"%02d"%number_in_kind
            root=BASE/label
            reg=root/"registration.json"
            doc=read(reg)
            order=doc["config"]
            if (order["id"]!=label or order["study"]!="development"
                    or (order.get("calibration_cracks") is not None)!=(kind=="row-pressure")):
                raise ValueError("Wrong pool")
            n=str(order["count"])
            files=[]
            seals[str(reg)]=digest(reg)
            for name in order["order"]:
                ep=root/name
                if not ep.exists() and kind=="row-dev":
                    continue
                check=verified(ep)
                if read(check("start.json"))["registration"]!=seals[str(reg)]:
                    raise ValueError("Invalid membership")
                f=check("private/flight/flight.jsonl")
                if {k:v for k,v in lines(f)[0]["goals"].items() if k!="H"}!=doc["goals"]:
                    raise ValueError("Changed public geometry")
                seals[str(f)]=digest(f)
                files.append((ep,f))
            if kind=="row-dev":
                ordinary.extend(compare_layout(files,label,h,opt))
                # Append all arms only after the last forecast for this layout.
                for _,f in files:
                    routes[n].extend(legs(f,label)[0])
                h["release_routes"][n]=profile(routes[n])
                h["legs"].extend(flight_history([f for _,f in files])[0])
            else:
                # Use only the exact preregistered prior of each pressure group.
                f=Path(order["history"])
                if digest(f)!=doc["files"][str(f)]:
                    raise ValueError("Price profile changed")
                prices=read(f)
                if any("row-pressure" in k for k in prices["sources"]):
                    raise ValueError("No pressure transfers")
                seals[str(f)]=digest(f)
                prices.setdefault("release_routes",{})
                stress.extend(compare_layout(files,label,prices,opt))
    return dict(sources=seals,ordinary=ordinary,pressure=stress,
        ordinary_check=errors(ordinary),pressure_check=errors(stress),
        ordinary_first=errors([r for r in ordinary if r["exact_max"] is None]),
        pressure_first=errors([r for r in stress if r["exact_max"] is None]),
        protocol="Ordinary layout held forward in time. Pressure development uses each archived initial prior. "
                 "Retrospective hypotheses. Movement prices only, never a hardware guarantee.",
        program=digest(Path(__file__)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--through",type=int,required=True)
    p.add_argument("--pressure",type=int,default=0)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=audit(args.through,args.pressure,read(args.config))
    write(args.out,result)
    for key in ("ordinary_check","pressure_check","ordinary_first","pressure_first"):
        print(key,result[key])
