"""One observed, jointly feasible decision changed at a time in offline replay.

No model, no real deployment. Ignore the economic margin *only* for the
requested counterfactual. The event engine still requires proof, write,
source, permissions, same question sequence, images and returned fields.
Never label one hindsight-best branch as an implementable policy.
"""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from research.flexed_v8.conditional_choice import candidates,select
from research.flexed_v8 import material_execution as executor
from scripts.flexed_v8_same_material import Recording,Measured,Unsupported,trial,paired_execution
from scripts.flexed_v8_material_protocol import history_path
from scripts.flexed_v8_diagnostics import write
from research.flexed_v8.referee import read


def decisions(n,*,omit_motion=()):
    cfg=trial(n)
    try:
        tape=Recording(n,"flexed",Measured(cfg,omit_motion=omit_motion))
    except Unsupported as err:
        return dict(group=n,gap=str(err))
    h=dict(read(cfg["history"]),two_views=read(history_path(cfg)))
    cases=[]
    def rerun(which=None):
        calls=[]
        tape.clock.missing=None
        tape.clock.visits=[]
        actual=[]
        notes=[]
        def choose(plan,facts,later,frame,schema,costs,opt,age,allowed,**kw):
            index=len(calls)
            q=select(plan,facts,later,frame,schema,costs,opt,age,allowed,**kw)
            incumbent=q["selected"]
            per=q["scores"]
            ok=[k for k in per if per[k].get("risk_delta",1.)<=0
                and q["checks"][k]["ok"] and "gain_s" in per[k]]
            alternatives=[k for k in ok if k!=incumbent]
            if incumbent!="W":
                alternatives.append("W")
            stamp=(frame.at,tuple(sorted(facts.items())),later,kw.get("stored",()),incumbent)
            if which is None:
                for key in alternatives:
                    cases.append((index,stamp,key,per.get(key,{}).get("gain_s")))
            elif index==which[0]:
                _,observed,key,_=which
                if stamp!=observed or key not in alternatives:
                    raise Unsupported("changed-prefix")
                actual.append(index)
                if key=="W":
                    q.update(selected="W",delayed=later,why="single-hold")
                else:
                    routes=[plan.route(facts,w,later) for w in plan.active_bits(facts)]
                    options=candidates(plan,plan.next(facts,later),facts,routes,allowed,
                                       frame.at,later,kw.get("stored",()),opt)
                    found=[k for k in options if k.label==key]
                    if len(found)!=1:
                        raise Unsupported("ambiguous-operation")
                    a=found[0]
                    q.update(selected=key,visits=a.visits,target=a.visits[0],delayed=a.later,
                             proof=q["checks"][key],return_order=a.follow,why="single-economic-control")
            calls.append(stamp)
            return q
        with patch.object(executor,"select",choose):
            try:
                v=paired_execution(n,h,tape,"full",examine=notes.extend)
            except Unsupported as e:
                return dict(gap=tape.clock.missing or str(e))
        if which and actual!=[which[0]]:
            return dict(gap="did-not-reach-decision")
        if v["expired"]:
            return dict(gap="timed-out-decision")
        selected=[i for i,row in enumerate(notes) if row.get("stage") in ("pending","after-shutter")]
        if which:
            i,_,key,_=which
            if i>=len(selected) or notes[selected[i]].get("selected")!=key:
                return dict(gap="superseded-decision")
            k=selected[i]
            stop=selected[i+1] if i+1<len(selected) else len(notes)
            issued=[r for r in notes[k+1:stop] if r["event"]=="advance"]
            if ((key=="W" and issued) or (key!="W" and (len(issued)!=1
                    or issued[0]["selected"]!=key or issued[0]["step"]!=notes[k]["step"]
                    or issued[0]["site"]!=notes[k]["target"]))):
                return dict(gap="no-matching-action")
        movements=["-".join((a,b)) for a,b in tape.clock.visits]
        sources={"-".join(key):tape.clock.motion_sources[key] for key in tape.clock.visits}
        return dict({k:v[k] for k in ("elapsed","P","G","calls","wait","travel","shots","expired")},
                    movement=movements,contributors=sources)
    base=rerun()
    if base.get("gap"):
        return dict(group=n,**base)
    outcomes=[]
    for case in cases:
        index,stamp,target,price=case
        out=rerun(case)
        if not out.get("gap"):
            out["difference"]=round(out["elapsed"]-base["elapsed"],6)
        outcomes.append(dict(out,index=index+1,at=stamp[0],incumbent=stamp[-1],candidate=target,
                             prior_gain=price))
    return dict(group=n,reference=base,cases=outcomes)


def by_source(n):
    """Remove competing motion clocks in turn. Do not drop a service or
    substitute another reading. Compare only if the reference launch
    sequence and physical path are unchanged. Camera spans stay pooled.
    """
    exclusions=[("all",()),("no-original",("original",)),("no-typefly",("typefly",)),
                ("no-srdrone",("srdrone",)),("flexed-only",("original","typefly","srdrone"))]
    def lookup(v):
        return {(r["index"],r["at"],r["incumbent"],r["candidate"]):r for r in v.get("cases",())}
    baseline=decisions(n)
    if "reference" not in baseline:
        return dict(group=n,reason=baseline.get("gap","no-reference"),rows=[])
    full=lookup(baseline)
    rows=[]
    for label,removed in exclusions:
        variant=baseline if not removed else decisions(n,omit_motion=removed)
        ref=variant.get("reference",{})
        pairs=lookup(variant)
        for k,old in full.items():
            case=pairs.get(k,{})
            gap=(variant.get("gap") or
                 ("changed-reference" if ref.get("movement")!=baseline["reference"]["movement"] else None)
                 or case.get("gap") or ("changed-prefix" if not case else None)
                 or ("changed-alternative" if old.get("movement") and
                     case.get("movement")!=old["movement"] else None))
            row=dict(group=n,clocks=label,index=k[0],at=k[1],observed=k[2],alternative=k[3],
                     status=gap or "conditional",difference_s=None if gap else case["difference"],
                     other_only="",extra="",omitted="")
            if not gap:
                from collections import Counter
                x,y=Counter(case["movement"]),Counter(ref["movement"])
                row["extra"]=" ".join(sorted((x-y).elements()))
                row["omitted"]=" ".join(sorted((y-x).elements()))
                row["other_only"]=" ".join(edge+"="+"/".join(arms)
                    for edge,arms in sorted(case["contributors"].items()) if "flexed" not in arms)
            rows.append(row)
    return dict(group=n,rows=rows)


def history_influence(n):
    """Delete one pre-existing service layout at a time, after the replay.

    Inspect only the local action on a validated prefix, never its realized
    future or a hindsight-selected policy. Clock origins and missing support
    must remain explicit. No estimate of mission speed is made here.
    """
    from copy import copy
    from collections import Counter
    from scripts.flexed_v8_material_protocol import BASE
    from research.flexed_v8.referee import lines
    from research.flexed_v8.conditional_choice import role,reservation_basis
    cfg=trial(n)
    root=BASE/cfg["id"]/"flexed"
    states=[]
    def take(plan,facts,later,frame,schema,costs,opt,age,allowed,**kw):
        quote=select(plan,facts,later,frame,schema,costs,opt,age,allowed,**kw)
        # Freeze the live prefix, including only already paid motion.
        c=copy(costs)
        for k,v in vars(c).items():
            if isinstance(v,(dict,list)):
                setattr(c,k,copy(v))
        states.append(((plan,dict(facts),later,frame,schema,c,dict(opt),age,allowed),
                       {k:v for k,v in kw.items() if k!="until"},quote))
        return quote
    try:
        tape=Recording(n,"flexed",Measured(cfg))
        if not read(root/"grade.json")["strict"]:
            raise Unsupported("no-strict-delivery")
        h=dict(read(cfg["history"]),two_views=read(history_path(cfg)))
        with patch.object(executor,"select",take):
            r=paired_execution(n,h,tape,"full")
        if r["expired"] or tape.clock.missing:
            raise Unsupported(tape.clock.missing or "calculation-limit")
        actual=[q for q in lines(root/"private/robot/scheduler.jsonl")
                if q.get("stage") in ("pending","after-shutter")]
        if len(states)!=len(actual):
            raise Unsupported("different-observation-events")
        for (args,kw,q),original in zip(states,actual):
            if (q["selected"]!=original["selected"] or args[3].at!=original["at"]
                    or args[1]!=original["incumbent"]["visible"]
                    or args[0].follow!=tuple(original["incumbent"]["follow"])
                    or q["alternatives"]!=original["alternatives"]):
                raise Unsupported("changed-decision-prefix")
    except Unsupported as exc:
        return dict(group=n,reason=str(exc),rows=[])
    out=[]
    for i,((args,kw,q),observed) in enumerate(zip(states,actual),1):
        if not q["alternatives"]:
            continue
        plan,facts,later,frame,schema,cost,opt,age,allowed=args
        group=plan.next(facts,later)
        field=role(plan,schema,group)
        rows=cost.prior["two_views"]
        blocks=sorted({v["block"] for v in rows if v["field"]==field and v["n"]==len(group)})
        votes=Counter()
        supported=Counter()
        for block in blocks:
            c=copy(cost)
            sample=[v for v in rows if v["block"]!=block]
            c.prior=dict(cost.prior,two_views=sample)
            if reservation_basis(rows,field,len(group),opt)!=reservation_basis(sample,field,len(group),opt):
                votes["clock-change"]+=1
                continue
            trial_q=select(plan,facts,later,frame,schema,c,opt,age,allowed,**kw)
            if trial_q["why"]=="calculation-limit":
                votes["expired"]+=1
                continue
            if (q["alternatives"]!=trial_q["alternatives"] or
                    {k for k,p in q["checks"].items() if p["ok"]}!=
                    {k for k,p in trial_q["checks"].items() if p["ok"]}):
                raise ValueError("Service history changed physical authority")
            if not any("gain_s" in score for score in trial_q["scores"].values()):
                votes["no-quote"]+=1
                continue
            issued=trial_q["selected"]
            votes[issued[0]]+=1
            supported[issued]+=1
        out.append(dict(group=n,index=i,at=frame.at,action=q["selected"],removed=len(blocks),
                        same_order=supported[q["selected"]],wait=votes["W"],local=votes["P"],
                        advance=votes["G"],unpriced=votes["no-quote"],clock_change=votes["clock-change"],
                        expired=votes["expired"]))
    return dict(group=n,rows=out)


def export(path,observations):
    from csv import DictWriter
    rows=[]
    for item in observations:
        for r in item.get("cases",()):
            if bool(r.get("gap"))==("difference" in r):
                raise ValueError("Unclear alternative")
            rows.append(dict(group=item["group"],index=r["index"],at=r["at"],issued=r["incumbent"],
                 comparison=r["candidate"],gain_vs_wait_before_s=r.get("prior_gain"),
                 status=r.get("gap","conditional"),delta_vs_issued_s=r.get("difference")))
    if not rows:
        raise ValueError("Empty study")
    with path.open("x",newline="") as stream:
        writer=DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("file",type=Path)
    ap.add_argument("group",type=int,nargs="+")
    ap.add_argument("--table",type=Path)
    test=ap.add_mutually_exclusive_group()
    test.add_argument("--by-source",action="store_true")
    test.add_argument("--history",action="store_true")
    args=ap.parse_args()
    if args.by_source or args.history:
        from scripts.flexed_v8_cohort_report import save_table
        evaluate=history_influence if args.history else by_source
        observations=[evaluate(n) for n in args.group]
        write(args.file,observations)
        if args.table:
            save_table(args.table,[r for sample in observations for r in sample["rows"]])
        for sample in observations:
            print(sample["group"],len(sample["rows"]),sample.get("reason",""))
        raise SystemExit(0)
    data=[decisions(n) for n in args.group]
    write(args.file,data)
    if args.table:
        export(args.table,data)
    for sample in data:
        print(sample["group"],sample.get("gap",sample.get("reference")))
        for row in sample.get("cases",[]):
            print(row["at"],row["incumbent"],row["candidate"],row.get("gap",row.get("difference")))
