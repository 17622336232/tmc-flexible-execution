"""Paired mechanism controls on prospective task *templates* without model access.

Synthetic time profiles and complete sign enumeration are separate from the
new unknown layouts. Only the issued user instruction and calibration enter.
"""
from argparse import ArgumentParser
from itertools import product
from statistics import mean,median
from pathlib import Path
import json
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_joint_protocol import BANK,GROUPS,OPTIONS,SOURCES
from scripts.flexed_v8_stage_control import cell,masks,PHASES,prior,read,TEMPLATES,VERSIONS

ARMS={"full":("full",{}),"no-group":("full",dict(disable_grouping=True)),
      "no-P":("no-P",{}),"no-G":("no-G",{}),"no-delay":("no-delay",{}),
      "no-advance":("wait",{}),"fixed":("fixed",{})}
NAMES={n:dict((i,k) for k,i in TEMPLATES)[j] for n,j in zip(GROUPS,SOURCES)}


def cases():
    if OPTIONS!=VERSIONS["outcome"]:
        raise ValueError("Options differ")
    bank=read(BANK)
    for n in GROUPS:
        h=prior(n,bank)
        for bits,profile in product(masks(n),PHASES):
            for arm,(mode,change) in ARMS.items():
                diagnostics={}
                def collect(events,model):
                    p=0
                    local=[]
                    ignored=0
                    for step in events:
                        if step.get("event")=="advance" and step["selected"].startswith("P"):
                            p+=1
                            site=step["site"]
                            k="S"+site[1:]
                            if step["t"]>model.returned.get(k,0.)+1.e-7:
                                raise ValueError("Past reply")
                            img=next((r for r in events if r["event"]=="advance-photo" and
                                      r["step"]==step["step"] and r["site"]==site),None)
                            if img:
                                pos=next((name for name in model.env.frames if name==img["exposure"]),None)
                                if not pos:
                                    raise ValueError("Missing source")
                                local.append((site,img["received"]<model.returned[k]))
                            if site not in model.accepted:
                                ignored+=1
                    chosen=[e for e in events if e.get("event")=="selection"]
                    diagnostics.update(early_shutters=sum(t for _,t in local),not_required=ignored,
                                       guessed=p,point_checks=len(chosen),
                                       max_check_ms=max((e.get("compute_s",0.)*1000 for e in chosen),default=0.))
                try:
                    r=cell(n,bits,profile,"outcome",h,mode=mode,changes=change,examine=collect)
                    if r["P"]!=diagnostics.pop("guessed"):
                        raise ValueError("Wrong advance count")
                except Exception as ex:
                    raise ValueError((n,bits,profile,arm)) from ex
                yield dict(r,task=NAMES[n],arm=arm,**diagnostics)


def audit(rows):
    key=lambda r:(r["scope"],r["case"],r["profile"],r["arm"])
    expected={(n,"".join(str(int(b)) for b in mask),p,arm)
              for n in GROUPS for mask in masks(n) for p in PHASES for arm in ARMS}
    store={key(r):r for r in rows}
    if len(store)!=len(rows) or set(store)!=expected:
        raise ValueError("A side is missing")
    for n in GROUPS:
        observed=[r for r in rows if r["scope"]==n]
        for arm in ARMS:
            choices=[r for r in observed if r["arm"]==arm and not r["expired"]]
            if len({r["width"] for r in choices})>1:
                raise ValueError("Width conditioned on an unknown clock or release")
    for r in rows:
        if (r["profile"]=="no-window" and (r["P"] or r["G"])
                or r["arm"]=="no-advance" and (r["P"] or r["G"])
                or r["arm"]=="no-P" and r["P"] or r["arm"]=="no-G" and r["G"]
                or r["arm"]=="no-group" and r["width"]>1):
            raise ValueError("Control leaked")
    return store


def aggregate(rows):
    store=audit(rows)
    for by,group in [("all","all")]+[("task",name) for name in NAMES.values()]+[("profile",p) for p in PHASES]:
        for arm in ARMS:
            group_rows=[r for r in rows if (by=="all" or r[by]==group) and r["arm"]==arm]
            pairs=[(r,store[r["scope"],r["case"],r["profile"],"full"]) for r in group_rows]
            compare=[a["elapsed"]-b["elapsed"] for a,b in pairs]
            yield dict(scope=by,group=group,arm=arm,n=len(group_rows),
                       full_faster=sum(t>1e-5 for t in compare),full_slower=sum(t< -1e-5 for t in compare),
                       full_gain_s=round(mean(compare),6),median_gain_s=round(median(compare),6),
                       with_cpu_gain_s=round(mean(a["measured_total_s"]-b["measured_total_s"] for a,b in pairs),6),
                       **{k:round(mean(r[k] for r in group_rows),6) for k in
                          ("elapsed","measured_total_s","wait","travel","calls","shots","cpu_ms","overlap")},
                       **{k:sum(r[k] for r in group_rows) for k in
                          ("P","G","W","delayed","early_shutters","not_required","held","checks","expired")},
                       max_check_ms=round(max(r["max_check_ms"] for r in group_rows),5),
                       groups=sum(r["width"]>1 for r in group_rows))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("ledger",type=Path)
    parser.add_argument("--read",action="store_true")
    parser.add_argument("--table",type=Path)
    opt=parser.parse_args()
    if not opt.read:
        with opt.ledger.open("x",encoding="utf-8") as f:
            for row in cases():
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
    table=list(aggregate([json.loads(s) for s in opt.ledger.read_text().splitlines()]))
    for r in table[:len(ARMS)]:
        print(*(r[k] for k in ("arm","n","full_faster","full_slower","full_gain_s","with_cpu_gain_s","expired")))
    if opt.table:
        save_table(opt.table,table)
