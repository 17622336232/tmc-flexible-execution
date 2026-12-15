"""Cross-domain diagnostic, with a complete grid rather than chosen successes.

Open instructions and two public camera specifications. No retroactive approval
on an earlier trial. Every sequence and all permissions here are synthetic.
"""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean

from research.flexed_v8.dual_sensor import opposite
from research.flexed_v8.inspection import stations,Inspection
from research.flexed_v8.mobile import Costs
from research.flexed_v8.paired_choice import Window,certificate
from research.flexed_v8.task_constraints import TimingScope
from scripts.flexed_v8_contingency import (FRONTS,POLICIES,RATES,config,exhaustive,fixture,
                                          tabulate,write,read,simulate,masks)

DOMAINS=(22,36)


def scenario(base,n,backwards,reverse,parallel):
    cfg=config(n)
    t=cfg["transfer"]
    schema=Inspection.load(dict(t,max_surveys=4))
    if schema.collective or n not in DOMAINS:
        raise ValueError("Expected a local gate")
    order=FRONTS[::-1] if backwards else FRONTS
    tail=tuple(opposite(v) for v in (order[::-1] if reverse else order))
    plan=replace(base.plan,order=order,follow=tail,batch=False,advance=parallel,epoch="synthetic")
    scope=TimingScope.issued(cfg["instruction"],schema,parallel=parallel,combine=True,defer=True)
    places=dict(stations(t["scene"],4),H=dict(x=-6.,y=-3.,z=1.194,yaw=.74))
    return replace(base,plan=plan,schema=schema,scope=scope,prices=Costs(places,base.prices.prior))


def resource_cut(ctx):
    """Compare separate per-optional-visit checks with a shared request limit.

    Fronts obligatorily cost four calls. Align the two reserved calls on
    both sides. Every optional visit is tested in its own world in the weak
    control, including all mandatory costs. Count combinations admitted by
    that control but exceeding even the no-repair capacity. Independent of
    time/motion feasibility and never used for execution.
    """
    plan=ctx.plan
    info=[]
    for bits in masks(False):
        world=dict(zip(FRONTS,bits))
        info.append((sum(bits),len(plan.route({},world,False))))
    if any(n!=4+count for count,n in info):
        raise ValueError("Unknown width")
    check=[]
    for limit in range(4,ctx.requests):
        frame=Window(plan.order[0],ctx.deadline,ctx.motion,limit,True)
        joint=certificate(plan,{},False,frame,ctx.prices.goals,ctx.policy,advance=plan.order[1])
        isolated=all(n+2<=limit for count,n in info if count<=1)
        # Joint gate considers other resources too. Separate out the
        # pure request certificate rather than attributing a time veto to it.
        budget=joint["sends"]<=limit
        if budget!=all(n+2<=limit for _,n in info):
            raise ValueError("Incorrect simultaneous request check")
        check.append(dict(limit=limit,isolated=isolated,joint_slots=budget,
                          full_admitted=joint["ok"] and plan.advance,
                          overflow=sum(n>limit for _,n in info) if isolated else 0,
                          lacks_reserve=sum(n+2>limit for _,n in info) if isolated else 0))
    return check


def conditions():
    return product(DOMAINS,(False,True),(False,True),(False,True),RATES)


def study():
    base=fixture(36)
    table=[]
    for n,backwards,reverse,parallel,scale in conditions():
        ctx=scenario(base,n,backwards,reverse,parallel)
        runs=exhaustive(ctx,scale)
        outcome=tabulate(runs)
        if not parallel and any(r["moved"] for r in outcome.values()):
            raise ValueError("Violation of blocking control")
        record=dict(scene=config(n)["transfer"]["scene"],
                    backwards=backwards,reverse=reverse,parallel=parallel,scale=scale,
                    totals=outcome,bound=resource_cut(ctx))
        record["details"]=[dict(bits=row["bits"],values={
                 k:{name:r[name] for name in ("order","calls","restricted_s","moved","later","overlap","wasted")}
                 for k,r in row["runs"].items()}) for row in runs]
        table.append(record)
    return table


def report(results):
    print("scene parallel clock",*POLICIES)
    for scene,allowed,scale in product(("campus","warehouse"),(True,False),RATES):
        selected=[q for q in results if (q["scene"],q["parallel"],q["scale"])==(scene,allowed,scale)]
        if len(selected)!=4:
            raise ValueError("Missing schedule cells")
        print(scene,allowed,scale,*[round(mean(row["totals"][p]["seconds"] for row in selected),3)
                                    for p in POLICIES])
    print("slots-only boundary",next(r for r in results[0]["bound"] if r["limit"]==7))


def comparison(table):
    """Preserve the original controls and every matched intervention.

    The first two alternatives isolate a changed return decision. The last
    two isolate time-only support once the next job is already known. None
    of these modify a paper baseline's submitted program or a stored grade.
    """
    contexts=fixture(36)
    output=[]
    for row in table:
        n=36 if row["scene"]=="warehouse" else 22
        v=scenario(contexts,n,row["backwards"],row["reverse"],row["parallel"])
        arms=[]
        for branch in row["details"]:
            bits=tuple(k=="1" for k in branch["bits"])
            metrics={k:q["restricted_s"] for k,q in branch["values"].items()}
            reactions={}
            for name,style,share in (("direct","direct",False),("adaptive","adaptive",False),
                                     ("clock",None,True),("both","adaptive",True),
                                     ("direct_clock","direct",True),("next_front","direct",True)):
                settings=dict(v.policy,resolved_timing=style,fixed_follow_clock=share)
                c=replace(v,policy=settings)
                run=simulate(c,"next_front" if name=="next_front" else "flexed",bits,row["scale"])
                if not run["passed"] or run["delivered"]!=sum(bits)+4 or not row["parallel"] and run["moved"]:
                    raise ValueError("Different task")
                metrics[name]=run["restricted_s"]
                reactions[name]=[a["post_return"] for a in run["actions"] if "post_return" in a]
            arms.append(dict(bits=branch["bits"],times=metrics,reactions=reactions))
        output.append(dict(scene=row["scene"],backwards=row["backwards"],reverse=row["reverse"],
                        parallel=row["parallel"],scale=row["scale"],outcomes=arms))
    return output


def compare_report(changes):
    from collections import Counter
    methods=("known_next","later","joint_fronts","flexed","direct","adaptive","clock","direct_clock","both","next_front")
    print("scene parallel clock",*methods)
    for scene,allowed,scale in product(("campus","warehouse"),(True,False),RATES):
        values=[u for r in changes if (r["scene"],r["parallel"],r["scale"])==(scene,allowed,scale)
                for u in r["outcomes"]]
        if len(values)!=64:
            raise ValueError("Missing branch or order")
        print(scene,allowed,scale,*[round(mean(u["times"][i] for u in values),3) for i in methods],
              dict(Counter(z for u in values for z in u["reactions"]["both"])))


def map_control(base):
    ctx=scenario(base,22,False,False,True)
    rows=[]
    for block in (False,True):
        for mode in (*POLICIES,"next_front"):
            for option in (None,"direct","adaptive"):
                kept=dict(ctx.policy,resolved_timing=option)
                c=replace(ctx,policy=kept,closed_direct=(("S2","D1"),) if block else ())
                result=simulate(c,mode,(True,False,False,False))
                rows.append(dict(block=block,policy=mode,option=option,
                            charged=result["restricted_s"],movement=result["flight"],
                            actions=[v["post_return"] for v in result["actions"] if "post_return" in v]))
                if not result["passed"] or result["delivered"]!=5:
                    raise ValueError("Lost a report requirement")
    return rows


FIELDS=("as_written","known_next","next_front","later","joint_fronts","flexed",
        "direct","adaptive","clock","direct_clock","both")
PUBLIC=Path("docs/FLEXED_V8_SCOPE_CONTROL.csv")


def summarize(changes):
    """Anonymized means per full 16-way cell. No schedules are selected."""
    expected={"".join(str(int(x)) for x in b) for b in masks(False)}
    rows=[]
    for r in changes:
        entries=r["outcomes"]
        if len(entries)!=16 or {u["bits"] for u in entries}!=expected:
            raise ValueError("Missing exposure combination")
        values={m:round(mean(v["times"][m] for v in entries),6) for m in FIELDS}
        compare={}
        for m in ("known_next","next_front","later","joint_fronts","flexed"):
            diff=[v["times"][m]-v["times"]["both"] for v in entries]
            compare[m+"_wins"]=sum(y>1e-5 for y in diff)
            compare[m+"_losses"]=sum(y< -1e-5 for y in diff)
        choices=[k for v in entries for k in v["reactions"]["both"]]
        rows.append(dict(scene=r["scene"],backwards=int(r["backwards"]),reverse=int(r["reverse"]),
           parallel=int(r["parallel"]),scale=r["scale"],count=len(entries),**values,**compare,
           direct_count=choices.count("direct"),postpone_count=choices.count("postpone"),
           restore_count=choices.count("restore")))
    return rows


def validate_table(rows):
    from math import isfinite
    keys=[(config(n)["transfer"]["scene"],int(b),int(r),int(p),s) for n,b,r,p,s in conditions()]
    if keys!=[(v["scene"],int(v["backwards"]),int(v["reverse"]),int(v["parallel"]),float(v["scale"])) for v in rows]:
        raise ValueError("Unexpected or incomplete design")
    for row in rows:
        if (int(row["count"])!=16 or any(not isfinite(float(row[k])) or not 0<float(row[k])<=720 for k in FIELDS)
                or any(int(row[k])<0 for k in row if k.endswith(("_wins","_losses","_count")))
                or any(int(row[k+"_wins"])+int(row[k+"_losses"])>16 for k in FIELDS if k+"_wins" in row)):
            raise ValueError("Inconsistent paired count or duration")
        if not int(row["parallel"]) and (any(int(row[k]) for k in row if k.endswith("_count"))
               or any(row[k]!=row["as_written"] for k in ("known_next","next_front"))):
            raise ValueError("Advance prohibited")
        if int(row["postpone_count"])==0 and row["direct_clock"]!=row["both"]:
            raise ValueError("Unexplained result without a change of order")
    return rows


def public_report(path):
    import csv
    with path.open(encoding="utf-8",newline="") as f:
        rows=validate_table(list(csv.DictReader(f)))
    for scene,allowed,scale in product(("campus","warehouse"),(1,0),RATES):
        group=[r for r in rows if (r["scene"],int(r["parallel"]),float(r["scale"]))==(scene,allowed,scale)]
        print(scene,allowed,scale,*[round(mean(float(r[k]) for r in group),3) for k in FIELDS])
    return rows


if __name__=="__main__":
    ap=ArgumentParser()
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--write",type=Path)
    mode.add_argument("--audit",type=Path)
    feature=ap.add_mutually_exclusive_group()
    feature.add_argument("--changes",action="store_true")
    feature.add_argument("--edge",action="store_true")
    feature.add_argument("--public",action="store_true")
    ap.add_argument("--export",type=Path)
    args=ap.parse_args()
    if args.public:
        if args.export or args.audit or args.write:
            ap.error("The public check is read-only")
        public_report(PUBLIC)
        raise SystemExit(0)
    if args.export and not args.changes:
        ap.error("Export requires the complete sensitivity matrix")
    rows=map_control(fixture(36)) if args.edge else study()
    if args.changes:
        rows=comparison(rows)
    if args.export:
        from scripts.flexed_v8_cohort_report import save_table
        save_table(args.export,validate_table(summarize(rows)))
    if args.write:
        write(args.write,rows)
    if args.audit and read(args.audit)!=rows:
        raise ValueError("Changed cross-domain controls")
    if args.changes and args.audit and PUBLIC.is_file():
        reference=[{k:str(v) for k,v in row.items()} for row in summarize(rows)]
        if reference!=public_report(PUBLIC):
            raise ValueError("Public table differs from reconstruction")
    if args.edge:
        for r in rows:
            if r["policy"]=="flexed":
                print(r)
    else:
        (compare_report if args.changes else report)(rows)
