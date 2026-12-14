"""Chronological audit of the single-read clock, independent of task grades."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean,median
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from research.flexed_v8.pair_schedule import estimate
from scripts.flexed_v8_mobile_packet_reply import decision_before_first_packet
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_diagnostics import write


def rolling(rows,minimum):
    available=defaultdict(list)
    report=[]
    failed=[]
    cohorts=sorted({q["block"].split("/")[0] for q in rows})
    for group in cohorts:
        all_blocks=dict(available)
        matched={k:v for k,v in all_blocks.items() if not k.endswith("/original")}
        supported=len(matched)>=minimum
        values=[]
        if supported:
            forecasts=[median(t for block in data.values() for t in block)
                       for data in (all_blocks,matched)]
        for q in rows:
            name=q["block"]
            if not name.startswith(group+"/") or q["n"]!=3 or q["role"]!="S":
                continue
            if q["status"]!="complete":
                failed.append(dict(group=group,status=q["status"],elapsed=q["duration"]))
                continue
            values.append(q)
            if supported and not name.endswith("/original"):
                report.append(dict(group=group,name=name,mixed=forecasts[0],same=forecasts[1],
                                   actual=q["duration"],earlier_blocks=len(matched)))
        for q in values:
            available[q["block"]].append(q["duration"])
    result={"rows":report,"failed":failed,"counts":len(report)}
    for col in ("mixed","same"):
        blocks=defaultdict(list)
        for q in report:
            blocks[q["name"]].append(q[col]-q["actual"])
        if not blocks:
            raise ValueError("No common support")
        by_group=defaultdict(list)
        for tag,v in blocks.items():
            by_group[tag.split("/")[0]].append(mean(map(abs,v)))
        result[col]=dict(mae=mean(mean(map(abs,v)) for v in blocks.values()),
            bias=mean(mean(v) for v in blocks.values()),blocks=len(blocks),
            mae_by_group={k:mean(v) for k,v in by_group.items()})
    return result


def capture_groups(groups):
    interventions=[]
    for group in groups:
        for method in ("flexed","without-history"):
            ep=BASE/group/method
            if not (ep/"digests.json").is_file():
                continue
            prefix=decision_before_first_packet(ep,state_only=True)
            if not prefix:
                continue
            s,c,policy,consent=prefix
            out=dict(group=group,method=method,at=s.at,later_visit_allowed=consent.on_owed,
                     cutoff=digest(ep/"digests.json"))
            for col,flag in (("mixed",False),("same",True)):
                out[col]=estimate(s,c,dict(policy,comparable_reader=flag))
            interventions.append(out)
    return interventions


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("profile",type=Path)
    parser.add_argument("groups",nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    h=read(args.profile)
    report=rolling(h["mobile"],4)
    controls=capture_groups(args.groups)
    write(args.out,dict(audit=report,proposals=controls,program=digest(Path(__file__)),
             profile=digest(args.profile),
             scope="Three-attachment single surveys only. All records from a group become available together after its last position. Duration forecast, not imputed completion."))
    print(report["counts"],len(report["failed"]))
    for name in ("mixed","same"):
        print(name,report[name])
    for v in controls:
        print(v["group"],v["method"],v["at"],v["mixed"].get("gain_s"),v["same"].get("gain_s"))
