"""Read-only, paired full-task analysis. New experiments cannot be sent here."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import json
from scripts.flexed_v8_prefix_lab import lab,version,certified
from scripts.flexed_v8_context_measure import save

PAIRED="872837e28c998fb4eb9fcd8b50da718a1826ce65f4cd3d2ec75851e77490b5de"
COLUMNS=("flexed","previous","deployed","srdrone","typefly")


def previous(history,mode):
    from scripts.flexed_v8_paired_programs import plan
    _,_,_,version_id,expected=plan()
    early=lab.lines(lab.HOME/"other01.jsonl")
    path=lab.HOME/"paired01.jsonl"
    if lab.digest(path)!=PAIRED or lab.digest(lab.HOME/"other01.jsonl")!=lab.EARLY:
        raise ValueError("Changed previous comparison")
    scheduled={(p,k) for p,k,m in expected if m==mode}
    if len(scheduled)!=sum(m==mode for p,k,m in expected):
        raise ValueError("Duplicate signed task")
    by={}
    def append(k,v):
        if k in by or k not in history or v["actual_requests"]:
            raise ValueError("Ambiguous previous program")
        by[k]=v
    group="flexed" if mode=="empirical" else "independent"
    for v in early:
        if v["arm"]==group:
            append(("other",lab.identity(v)[:-1]+("flexed",)),v)
    for v in lab.lines(path):
        if v["view"]==mode:
            k=(v["cohort"],lab.identity(v))
            if v["build"]!=version_id or k not in scheduled:
                raise ValueError("Unscheduled reference cell")
            append(k,v)
    if {k for k in by if k[0]!="other"}!=scheduled:
        raise ValueError("Missing earlier scheduled result")
    # Only contracts explicitly unchanged in the previous protocol can
    # reuse its deployment trace. Never silently fill a missing comparison.
    for k,rows in history.items():
        if k[0]!="other" and k not in scheduled:
            if rows[0]["arm"]!="deployed":
                raise ValueError("Incorrect unchanged reference")
            append(k,rows[0])
    if set(history)!=set(by) or any(v["actual_requests"] for v in by.values()):
        raise ValueError("Unpaired previous program")
    return by


def load(name,mode,refs):
    history,stamp,exact=refs
    p=lab.LAB/name
    agenda,quick=lab.staging(list(history))
    tag=version(mode,stamp,exact)
    final=lab.lines(p/"runs.jsonl")
    record=json.loads((p/"series.json").read_text())
    if record!=lab.manifest(mode,tag,agenda,quick,record["workers"]):
        raise ValueError("Mismatch in controller identity")
    rows,chain=lab.recovered(p,agenda,tag)
    if (len(rows)!=len(agenda) or not final or final[-1]["verified_chain"]!=chain or
        sum(r["newly_simulated"] for r in final)!=len(rows) or
        any(r["new_model_requests"] or r["build"]!=tag for r in final)):
        raise ValueError("Changed experiment")
    return rows,final


def analyze(rows,history,mode):
    baseline=previous(history,mode)
    places=defaultdict(list)
    marks=Counter()
    for r in rows:
        k=(r["period"],lab.identity(r))
        earlier=baseline[k]
        places[r["period"]].extend([r,dict(earlier,arm="previous"),*history[k]])
        x=r["pricing"]
        reason=x.get("initial","not-offered")
        decision=x.get("decision","not-offered")
        marks[k[0],r["task"],reason,decision,earlier.get("width"),r.get("width"),
              bool(earlier.get("clipped") or r.get("clipped"))]+=1
    summary=[]
    for period,data in places.items():
        agenda,_=lab.staging(list(history))
        jobs=[job for p,job in agenda if p==period]
        controls=[v for v in data if v["arm"]=="flexed"]
        if len(data)!=len(jobs)*len(COLUMNS):
            raise ValueError("Missing program")
        if any(x["without_overrun"]>1 for x in lab.controls(controls,schedule=lambda:jobs)):
            raise ValueError("Future observation changed the initial plan")
        for x in lab.compare(data,modes=COLUMNS,reverse=()):
            if x["weight"]!="design":
                continue
            if x["clock"]=="all" or x["task"] in (0,82):
                summary.append(dict(x,period=period,policy=mode))
    reasons=[dict(period=k[0],task=k[1],initial=k[2],decision=k[3],previous=k[4],
                  width=k[5],either_limit=k[6],cases=count,policy=mode) for k,count in marks.items()]
    return summary,reasons


def main(first,second,dest):
    certified()
    references=lab.references()
    all_stats=[]
    marks=[]
    timing=[]
    for label,mode in ((first,"empirical"),(second,"independent")):
        rows,runs=load(label,mode,references)
        output,why=analyze(rows,references[0],mode)
        marks.extend(why)
        all_stats.extend(output)
        timing.extend(runs)
        for name in lab.COHORTS:
            for t in (0,82,84,85):
                selected=[r for r in output if r["period"]==name and r["clock"]=="all" and r["task"]==t]
                if selected:
                    print(mode,name,t," ".join("%.2f"%x["total_s"] for x in selected))
    for key,series in (("PROGRAMS",all_stats),("MARKS",marks),("RUNTIME",timing)):
        save(dest,key,series)


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("empirical")
    a.add_argument("independent")
    a.add_argument("prefix",type=Path)
    args=a.parse_args()
    main(args.empirical,args.independent,args.prefix)
