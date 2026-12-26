"""Matched full-delivery diagnostic for *late* offers, not measured GPT flights.

Model the first observation as an ordinary answer with its actual measured
field and a delegation to inspect the other still-possible sites. Which
side the ordinary reply visits first is varied symmetrically. No service
is attached to this test and no field is copied to the opposite side.
"""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from statistics import mean

from research.flexed_v8.dual_referee import reference,result_list
from research.flexed_v8.dual_sensor import opposite
from research.flexed_v8.attachments import shown_ids
from scripts.flexed_v8_receipt_harness import execute
from scripts.flexed_v8_width_control import (Camera,Calendar,DUOS,controls,prior,study,mission_costs,
    calibrate,read,BANK,PHASES)
from scripts.flexed_v8_window_clocks import platform
from scripts.flexed_v8_stage_control import verified_exposures
from scripts.flexed_v8_context_measure import save

TASK=86
SITES=("S1","S2","S3","S4")
VIEWS=("S1","D1")
PREFERENCES=("each","together")


def devices(registry,front,side):
    return [dict(identity=k,extinguisher_present=b,blocked=not a,approach_obstructions=[] if a else ["car"])
              for k,a,b in zip(registry,front,side)]


class Handoff(Camera):
    """These responses are interventions. They are never evidence of offer frequency."""
    def __init__(self,body,sensor,front,side,start,mode,clock):
        super().__init__(body,sensor,front,PHASES[clock],duo=DUOS[clock])
        self.initial=start
        self.preference=mode
        self.side=side
        self.ordinary=0

    def observation(self,k):
        if k.startswith("D"):
            value=self.side[int(k[1:])-1]
            return dict(fixture=dict(extinguisher_present=value,possible=value))
        return super().observation(k)

    def request(self,prompt,data,images):
        if self.calls==0:
            self.calls=1
            self.ordinary+=1
            self.env.now=self.slot()
            return dict(action=dict(type="move",goal=self.initial))
        if self.calls==1 and not self.dispatch_signal:
            pic=data["current_image_id"]
            if self.env.active!=self.initial or pic not in shown_ids(data):
                raise ValueError("Missing first view")
            self.calls+=1
            self.ordinary+=1
            self.env.now=self.slot()
            self.accepted[self.initial]=self.env.now
            self.asked.append((self.initial,pic))
            obs=dict(object_id=self.initial,facts=self.observation(self.initial),evidence_image_id=pic)
            work=dict(coverage="all",keep_if=dict(blocked=False,extinguisher_present=True),
                      finish="H",on_read=self.preference)
            target=opposite(self.initial)[0]+"2"
            return dict(records=[obs],work=work,action=dict(type="move",goal=target))
        return super().request(prompt,data,images)


def duty(cfg,model,report):
    """After return, run the independent task evaluator on this synthetic scene."""
    devices_here=devices(model.schema.registry,model._answers,model.side)
    expected,truth,parse=reference(cfg,devices_here,report)
    details={r["object_id"]:r["evidence_image_id"] for r in report["records"]}
    seen=verified_exposures(model.env,details,model.asked)
    if (not set(expected)<=set(details) or len(details)!=len(report["records"]) or
            len(seen)!=len(model.asked) or len(set(model.asked))!=len(seen) or
            len(set(seen.values()))!=len(seen)):
        raise ValueError("Unproven or incomplete task evidence")
    for row in report["records"]:
        k,values,_=parse(row,set(SITES))
        if values!=truth.get(k):
            raise ValueError("Incorrect observation")
    # The report cannot accidentally satisfy the audit but give a wrong list.
    assigned={r["object_id"]:next(iter(r["facts"].values())) for r in report["records"]}
    got=sorted(v["asset_id"] for k,v in assigned.items() if k.startswith("S") and
            v["possible"] and assigned.get(opposite(k),{}).get("possible"))
    if got!=[v["asset_id"] for v in result_list(truth)]:
        raise ValueError("Incorrect delivered user list")
    return details


def inputs():
    cfg=study(TASK)
    h=prior(TASK-7,read(BANK))
    return cfg,calibrate(cfg,mission_costs(cfg,h),None),platform()


def trial(cfg,h,clocks,start,mode,phase,front,side,reduce,*,fixed_ms=None,extras=None,force=True):
    setup=controls(cfg)
    setup["policy"].update(observation_reduction=reduce,verify_observation_claims=True,require_write=True,
                           **(extras or {}))
    cal=Calendar(clocks,cfg["transfer"]["scene"])
    def make(body):
        cal.install(body)
        return Handoff(body,setup["inspection"],front,side,start,mode,phase)
    def check(body,model,report,log):
        evidence=duty(cfg,model,report)
        moves=[v for v in log if v["event"]=="pair-delegation" and v["accepted"]]
        excluded=[v for v in log if v["event"]=="excluded-by-receipt"]
        bound=[v for v in log if v["event"]=="relation-response" and v["status"]=="confirmed"]
        if (model.ordinary!=2 or len(moves)!=1 or len(bound)!=1 or bound[0]["visible"]!=1
                or any(v["event"]=="pair-handback" for v in log)):
            raise ValueError("The ordinary re-delegation did not execute")
        victim=opposite(start)
        eligible=not (front if start=="S1" else side)[0]
        if bool(excluded)!=(reduce and eligible and (force or mode=="each")) or ((victim not in evidence)!=bool(excluded)):
            raise ValueError("Wrong reduction")
        if excluded:
            match,=excluded[0]["witnesses"]
            if (match[:2]!=[victim,start] or evidence[start]!=match[-1] or
                    victim in excluded[0]["remaining"] or victim in moves[0]["order"]):
                raise ValueError("Changed or missing source")
        return dict(order=[k for k,pic in model.asked],matched=eligible,omitted=len(excluded),
                    width=model.widths[0],n_fields=len(evidence),later=moves[0]["step"] if "step" in moves[0] else 2)
    def configure(stack,robot):
        # Only this simulated actuator can test the unsupported width
        # intervention. No policy file, model output or text can enable it.
        robot.control_group_width=force
    result=execute(cfg,setup,h,make,check,fixed_ms=fixed_ms,configure=configure)
    return dict(start=start,preference=mode,phase=phase,primary="".join(str(int(b)) for b in front),
                secondary="".join(str(int(b)) for b in side),active=reduce,**result,
                thin=cal.stats["sparse"],missing=cal.stats["fallbacks"])


def combinations():
    """Protocol inputs for the virtual scene only. Plus first-side positive controls."""
    for a,b,c,d in product((False,True),repeat=4):
        yield (False,False,a,b),(False,True,c,d),"design"
    for v in (False,True):
        yield (True,False,v,not v),(True,True,not v,v),"retain"


def positions():
    for (front,side,kind),view,mode,phase in product(combinations(),VIEWS,PREFERENCES,PHASES):
        yield front,side,kind,view,mode,phase


def run(params,*,fixed_ms=None):
    for i,(front,side,kind,view,mode,phase) in enumerate(positions()):
        for reduced in (bool(i%2),not i%2):
            r=trial(*params,view,mode,phase,front,side,reduced,fixed_ms=fixed_ms)
            yield dict(pair=i,kind=kind,**r)
        if (i+1)%20==0:
            print("verified pairs",i+1,flush=True)


def compare(rows):
    pairs={(v["pair"],v["active"]):v for v in rows}
    expected=list(positions())
    if len(pairs)!=len(rows) or set(pairs)!=set(product(range(len(expected)),(True,False))):
        raise ValueError("Unmatched intervention")
    for i,(front,side,kind,view,mode,phase) in enumerate(expected):
        a,b=[pairs[i,k] for k in (False,True)]
        for v in (a,b):
            if ((v["start"],v["kind"],v["preference"],v["phase"])!=(view,kind,mode,phase)
                    or tuple(k=="1" for k in v["primary"])!=front
                    or tuple(k=="1" for k in v["secondary"])!=side
                    or not v["complete"] or v["later"]!=2):
                raise ValueError("Different intervention")
        target=opposite(view)
        want=kind=="design"
        if ((set(a["order"])-set(b["order"]))!=({target} if want else set())
                or set(b["order"])-set(a["order"]) or b["omitted"]!=int(want)
                or a["omitted"] or a["calls"]-b["calls"]!=int(want and mode=="each")):
            raise ValueError("Changed evidence demand or unmatched intervention")
        # Front positions 3 and 4 are independently clear with probability
        # 1/4, so distribute 9:3:3:1 across the four possible combinations.
        yield dict(start=view,preference=mode,phase=phase,kind=kind,
            multiplicity=3**sum(not k for k in front[2:]) if want else 1,
            measured=not (a["thin"] or a["missing"] or b["thin"] or b["missing"]),
            cancelled=b["omitted"],calls=a["calls"]-b["calls"],shots=a["shots"]-b["shots"],
            visits=len(a["legs"])-len(b["legs"]),base=a["elapsed"],new=b["elapsed"],
            travel=a["travel"]-b["travel"],wait=a["wait"]-b["wait"],
            saved=a["elapsed"]-b["elapsed"],overhead=b["cpu_ms"]-a["cpu_ms"],
            process_delta=(b.get("process_ms",0)-a.get("process_ms",0)
                           if "process_ms" in a and "process_ms" in b else None))


def table(paired):
    for view,mode,kind in product(VIEWS,PREFERENCES,("design","retain")):
        for p in ("all",*PHASES):
            cells=[r for r in paired if (r["start"],r["preference"],r["kind"])==(view,mode,kind)
                   and p in ("all",r["phase"])]
            supported=all(v["measured"] for v in cells)
            def avg(key):
                return mean(r[key] for r in cells for _ in range(r["multiplicity"]))
            measures={k:avg(k) if supported else None for k in ("base","new","saved","travel","wait","overhead")}
            budget=avg("saved") if supported and kind=="design" and mode=="together" else None
            yield dict(start=view,preference=mode,kind=kind,phase=p,pairs=len(cells),
                covered=sum(r["measured"] for r in cells),fields_avoided=avg("cancelled"),
                calls_avoided=avg("calls"),shots_avoided=avg("shots"),visits_avoided=avg("visits"),
                slower=sum(r["saved"]<-.05 for r in cells) if supported else None,
                process_delta_ms=avg("process_delta") if all(v["process_delta"] is not None for v in cells) else None,
                extra_three_seconds=budget,
                extra_failure_fraction=budget/(720.-avg("new")) if budget is not None else None,**measures)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--extended",action="store_true")
    args=p.parse_args()
    if not args.read:
        source=inputs()
        if args.extended:
            from scripts.flexed_v8_handoff_clocks import augmented
            source=source[:2]+(augmented(),)
        with args.data.open("x",encoding="utf-8") as f:
            for row in run(source):
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
    results=list(compare([json.loads(s) for s in args.data.read_text().splitlines()]))
    result=list(table(results))
    save(args.prefix,"HANDOFF",result)
    for row in result:
        if row["phase"]=="all":
            print(row)
