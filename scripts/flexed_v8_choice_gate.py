"""Compare a sealed new native offer against the same start and archived start.

No call, world, undisclosed positive label or subsequent model response
enters the scheduler. The gate also accepts an all-old *negative control*
for testing the harness. Only sealed new answers can qualify for deployment.
"""
from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
import json

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_choice_trial import audit,score,ROOT,decision,confirmed,digest_json,write
from scripts.flexed_v8_choice_history import snapshots,ONLY_PRIMARY
from scripts.flexed_v8_preference_control import (GROUPS,SOURCES,PHASES,masks,study,archive,prior,
                                                   evaluate,summary,save_table)
from scripts.flexed_v8_width_distribution import observations,PREVIOUS,weight,scenarios
from scripts.flexed_v8_scalar_control import Camera
from scripts.flexed_v8_stage_control import verified_exposures

ARMS=("archived","same-start","preferred")
DEPLOY=dict(ONLY_PRIMARY,width_preference=True,retain_explicit=True,support_groups=True)
BANK_HASH="eb7082875585df3690721637997a494e2c2a2413686153bb1c6a9e4fab107b6d"


def signed_filter(cfg,reply):
    """Offline public task consistency check only. No physical answers."""
    spec=cfg["transfer"]
    if spec.get("mode")!="paired":
        return True
    from experiments.task_attack.tasks import make_task
    text,query,_=make_task(spec["family"],[dict(identity=k,temperature=0) for k in spec["public_names"]],
                           Random(920000+int(cfg["id"][-2:])))
    if not cfg["instruction"].startswith(text.partition(" 报告中以 object_id")[0]):
        raise ValueError("Changed public task")
    work=reply.get("work")
    target=query.get("target")
    expected={"asset_id":target} if target else query["predicate"]
    return bool(isinstance(work,dict) and work.get("keep_if")==expected and
                all(type(work["keep_if"][k]) is type(v) for k,v in expected.items()))


def instrument(cfg,extra_bits=None):
    """Grade both permitted view orders using the natural task referee."""
    if extra_bits is not None and (cfg["transfer"].get("mode")!="paired"
            or cfg["transfer"]["scope"]!="all" or len(extra_bits)!=4
            or any(type(v) is not bool for v in extra_bits)):
        raise ValueError("Only a dual condition can use a separate fixture pattern")
    if cfg["transfer"].get("mode")!="paired":
        return Camera
    class Dual(Camera):
        def observation(self,k):
            if extra_bits is not None and k.startswith("D"):
                x=extra_bits[int(k[1:])-1]
                return dict(fixture=dict(extinguisher_present=x,possible=x))
            return super().observation(k)

        def required(self,delivered,records):
            from research.flexed_v8.dual_referee import reference
            self.final_exposures=verified_exposures(self.env,delivered,self.asked)
            devices=[]
            for i in range(4):
                # This stimulus is visible only to the independent check
                # after all movements and the robot's actual report.
                s=self.observation("S%d"%(i+1))["reading"]
                d=self.observation("D%d"%(i+1))["fixture"]
                blocked=s.get("blocked",False)
                devices.append(dict(identity=s["asset_id"],blocked=blocked,
                    approach_obstructions=["object"] if blocked else [],extinguisher_present=d["extinguisher_present"]))
            need,truth,parse=reference(cfg,devices,dict(records=records))
            sites={"S%d"%i for i in range(1,5)}
            if not set(need)<=set(delivered):
                raise ValueError("Unresolved task predicate or unsupported exclusion")
            for v in records:
                val=parse(v,sites)
                if not val or truth[val[0]]!=val[1] or delivered[val[0]]!=val[2]:
                    raise ValueError("Evidence not associated with the correct view")
            return set(need)
    return Dual


def by_arm(a,old,proposal):
    if a=="archived":
        return deepcopy(old)
    if a not in ("same-start","preferred") or not isinstance(proposal.get("work"),dict):
        raise ValueError("No controller offer to evaluate")
    reply=deepcopy(proposal)
    if a=="same-start":
        for k in ("on_read","on_follow"):
            reply["work"].pop(k,None)
    return reply


def trials(programs,bank,clocks,*,progress=None):
    for n,s in zip(GROUPS,SOURCES):
        original,_=confirmed(n)
        cfg=study(n)
        h=prior(s,bank)
        cam=instrument(cfg)
        for bits,p in product(masks(s),PHASES):
            seen={}
            for a in ARMS:
                if progress is not None:
                    progress.update(group=n,mask="".join(str(int(x)) for x in bits),phase=p,arm=a)
                actual=by_arm(a,original["output"],programs[n])
                key=digest_json(actual)
                # Identical *simulated* offers have just one timing
                # observation. Do not award extra credit for CPU noise.
                if key not in seen:
                    seen[key]=evaluate(n,bits,p,a,actual,h,clocks,extra=DEPLOY,clock_class=cam)
                yield dict(seen[key],arm=a,identical_input=a!=seen[key]["arm"])
        print("verified",n,flush=True)


def opposite_sweep(programs,bank,clocks,*,progress=None):
    """Unweighted support check for the dual task, independent of gate timing.

    Never use the actual unobserved contents of a fixture view. A different
    simulated camera supplies each of the 16 possible fixture patterns.
    """
    for n,s in zip(GROUPS,SOURCES):
        cfg=study(n)
        t=cfg["transfer"]
        if t.get("mode")!="paired" or t["scope"]!="all":
            continue
        h=prior(s,bank)
        for secondary in product((False,True),repeat=4):
            model=instrument(cfg,secondary)
            for primary in masks(s):
                args=dict(group=n,mask="".join(str(int(x)) for x in primary),
                          other="".join(str(int(x)) for x in secondary),phase="ordinary",arm="preferred")
                if progress is not None:
                    progress.update(args)
                row=evaluate(n,primary,"ordinary","preferred",programs[n],h,clocks,
                             extra=DEPLOY,clock_class=model)
                if not row["complete"] or row["calls"]>14 or row["elapsed"]>720 or row["travel"]>240:
                    raise ValueError("Incomplete independent crossed condition")
                yield dict(row,other=args["other"])


def selected(answers):
    """First-only uses and simulated artifacts cannot grant a natural run."""
    if {j["group"] for j in answers}!=set(GROUPS) or len(answers)!=len(GROUPS):
        return False
    return bool(decision(answers)["eligible_for_simulation"] and
                all(j["delegated"] and j["predicate"] for j in answers))


def causes(book,offered,prior_weights):
    """Demand the entire receipt chain on the *same* scenario and clock."""
    reached=set()
    attributed=set()
    for (n,m,p,a),v in book.items():
        if (a!="preferred" or n not in offered or v["first_width"]!=4 or v["adopted"]<4
                or not v["complete"] or book[n,m,p,"archived"]["first_width"]!=1):
            continue
        reached.add((n,m,p))
        if book[n,m,p,"same-start"]["first_width"]==1:
            attributed.add((n,m,p))
    affected=[(n,m,p) for n,m,p in sorted(attributed) if m in prior_weights[n]]
    def probability(n,m):
        return prior_weights[n].count(m)/(len(prior_weights[n])*len(prior_weights)*len(PHASES))
    return dict(changed_from_archived=sorted({k[0] for k in reached}),
                attributable_to_width=sorted({k[0] for k in attributed}),
                attributable_positions=len(attributed),weighted_positions=len(affected),
                attribution_weight=round(sum(probability(n,m) for n,m,p in affected),8),
                attributed_s=round(sum(probability(n,m)*(book[n,m,p,"same-start"]["elapsed"]-
                    book[n,m,p,"preferred"]["elapsed"]) for n,m,p in affected),6))


def contrast(rows,conditions,answers):
    blocks=list(summary(rows,ARMS))
    book={(r["group"],r["mask"],r["phase"],r["arm"]):r for r in rows}
    weights=list(scenarios(ARMS,book,weight(conditions,PREVIOUS),"prior"))
    weights+=list(scenarios(ARMS,book,weight(conditions,SOURCES),"joint-01"))
    weights+=list(scenarios(ARMS,book,weight(conditions,GROUPS),"field-02"))
    costs={r["arm"]:r["with_cost_s"] for r in weights if r["source"]=="prior"}
    offered={r["group"] for r in answers if r["group"] in (82,85,86) and r.get("explicit")
             and r["read"]=="together" and r["proposed"]==4}
    distribution=weight(conditions,PREVIOUS)
    trace=causes(book,offered,distribution)
    elapsed={r["arm"]:r["seconds"] for r in weights if r["source"]=="prior"}
    missing=sum(bool(r["missing_steps"]) for r in rows if r["mask"] in distribution[r["group"]])
    delta=mean(a["service_s"]-a["old_service_s"] for a in answers) if answers else None
    spare=costs["archived"]-costs["preferred"]
    verdict=dict(complete_positions=len(rows)//len(ARMS),costs=costs,proposed=sorted(offered),
                 **trace,without_cpu=elapsed,break_even_first_s=round(spare,6),
                 entry_delta_s=None if delta is None else round(delta,6),
                 entry_sensitivity_s=None if delta is None else round(spare-delta,6),
                 active_arms_with_formula=missing,
                 better=all(v["preferred"]<min(v["archived"],v["same-start"]) for v in (costs,elapsed)))
    # All positions have already passed the independent source checks.
    verdict["pass"]=bool(not missing and trace["attribution_weight"]>0 and trace["attributed_s"]>0
                         and verdict["better"] and selected(answers))
    return verdict,blocks,weights


def programmed():
    reg,positions,used=audit(fresh=True)
    if used!=1028 or len(positions)!=len(GROUPS) or not all(r["completed"] for r in positions):
        raise ValueError("No complete set of new replies")
    records=list(score())
    offers={}
    for row in records:
        n=row["group"]
        answer,=lines(ROOT/("job-%d"%n)/"model_calls.jsonl")
        offers[n]=answer["output"]
        row["predicate"]=signed_filter(study(n),offers[n])
    return reg["scope"],offers,records


def artificial():
    """Controls for the wiring only. No natural offer, no new model reply."""
    programs={n:confirmed(n)[0]["output"] for n in GROUPS}
    answers=[]
    for n,v in programs.items():
        v["work"].update(on_read="each" if n==84 else "together",on_follow="each")
        answers.append(dict(group=n,proposed=1 if n==84 else 4,read=v["work"]["on_read"],
                       explicit=True,typed_fields_complete=True,valid_start=True,delegated=True,
                       fallback=False,service_s=6.,old_service_s=6.,predicate=signed_filter(study(n),v)))
    return programs,answers


def mechanical(out,*,reverse=False):
    if out.resolve()==(ROOT/"gate").resolve():
        raise ValueError("Synthetic evidence cannot populate the development gate")
    out.mkdir(exist_ok=False)
    bank=list(snapshots())[-1][1]
    if reverse:
        proposal=confirmed(86)[0]["output"]
        proposal["action"]["goal"]="D1"
        with (out/"reverse.jsonl").open("x",encoding="utf-8") as f:
            for r in opposite_sweep({86:proposal},bank,list(archive())):
                if r["ordered_questions"].split()[0]!="D1":
                    raise ValueError("Changed starting observation")
                print(json.dumps(r,allow_nan=False),file=f)
        count=len(lines(out/"reverse.jsonl"))
        if count!=256:
            raise ValueError("Incomplete reverse fixture check")
        return dict(eligible=False,artificial_reverse=count)
    programs,checks=artificial()
    write(out/"inputs.json",dict(scope="offline-only",kind="synthetic-positive-control",rows=checks))
    return evaluate_suite(out,programs,checks,bank,"offline",list(archive()),negative=True)


def evaluate_suite(out,programs,checks,bank,scope,clocks,*,negative=False):
    tape=out/"events.jsonl"
    crossed=out/"crossed.jsonl"
    position={}
    try:
        with tape.open("x",encoding="utf-8") as f:
            for r in trials(programs,bank,clocks,progress=position):
                print(json.dumps(r,allow_nan=False),file=f)
        position.clear()
        with crossed.open("x",encoding="utf-8") as f:
            for r in opposite_sweep(programs,bank,clocks,progress=position):
                print(json.dumps(r,allow_nan=False),file=f)
        position.clear()
        observed=lines(crossed)
        if len(observed)!=256 or len({(x["mask"],x["other"]) for x in observed})!=256:
            raise ValueError("Incomplete two-condition grid")
        verdict,blocks,weights=contrast(lines(tape),list(observations()),checks)
        verdict["crossed_support"]=len(observed)
        save_table(out/"blocks.csv",blocks)
        save_table(out/"weights.csv",weights)
        result=dict(result=verdict,eligible=bool(not negative and scope=="gated-development" and verdict["pass"]))
    except Exception as e:
        result=dict(reason="unsupported-or-interrupted",failed=position,
                    error=type(e).__name__,message=str(e)[:240],eligible=False)
        raise
    finally:
        if "result" in locals():
            write(out/"status.json",dict(result,digests={p.name:digest(p) for p in out.iterdir() if p.is_file()}))
    return read(out/"status.json")


def run(out,*,negative=False):
    if negative:
        if out.resolve()==(ROOT/"gate").resolve():
            raise ValueError("The natural directory is reserved for registered offers")
        scope="offline"
        programs={n:confirmed(n)[0]["output"] for n in GROUPS}
        checks=[]
    else:
        if out!=ROOT/"gate":
            raise ValueError("Only one registered gate")
        scope,programs,checks=programmed()
    bank=list(snapshots())[-1][1]
    out.mkdir(exist_ok=False)
    write(out/"observed.json",bank)
    if digest(out/"observed.json")!=BANK_HASH:
        raise ValueError("Chronological history changed")
    args=dict(scope=scope,answers=checks,history=BANK_HASH,programs_hash=digest_json(programs))
    write(out/"start.json",args)
    if not negative and not selected(checks):
        write(out/"status.json",dict(reason="insufficient-or-unsupported-offer",eligible=False))
        return read(out/"status.json")
    return evaluate_suite(out,programs,checks,bank,scope,list(archive()),negative=negative)


if __name__=="__main__":
    p=ArgumentParser()
    options=p.add_mutually_exclusive_group()
    options.add_argument("--negative-control",type=Path)
    options.add_argument("--width-control",type=Path)
    options.add_argument("--reverse-control",type=Path)
    args=p.parse_args()
    if args.width_control or args.reverse_control:
        print(mechanical(args.width_control or args.reverse_control,reverse=bool(args.reverse_control)))
    else:
        print(run(args.negative_control or ROOT/"gate",negative=bool(args.negative_control)))
