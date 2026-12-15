"""Pre-flight identifiability check. No robot answer, score or service call.

Hold the physical platform and task-independent clock support fixed. Test
both possible GPT preferences (hypotheses, never historical permissions)
and apply the production cost comparator. Multipliers are sensitivity
analyses. They are never saved to the robot's prior.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from research.flexed_v8.mobile import State,Costs
from research.flexed_v8.inspection import stations
from research.flexed_v8.intent import Intention
from research.flexed_v8.survey_completion import whole
from research.flexed_v8.decision_clocks import adjust
from research.flexed_v8.read_plan import price
from research.flexed_v8.referee import read
from research.flexed_v8.history import digest
from scripts.flexed_v8_generalization import config,GROUPS,PRIOR,EXPECTED
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_diagnostics import write


def frozen():
    if digest(PRIOR)!=EXPECTED:
        raise ValueError("Changed role support")
    return dict(read(Path(config(GROUPS[0])["history"])),leg_span=4.5,
                whole_surveys=read(BASE/"cross-survey-calibration-01/clocks.json"),
                decision_clocks=read(BASE/"survey-decision-clocks-01/clocks.json"),
                probe_blocks=read(PRIOR))


def evaluate(cfg,history,*,reverse=False,move=1.,single=1.,group=1.):
    if cfg["transfer"].get("scope")!="all":
        raise ValueError("No shared terminal bound for a stopping or gated task")
    order=("S1","S2","S3","S4")
    if reverse:
        order=order[::-1]
    goals=dict(stations(cfg["transfer"]["scene"],4),H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
    hist=dict(history,whole_surveys=[dict(r,single=r["single"]*single) for r in history["whole_surveys"]],
              probe_blocks=[[dict(r,seconds=r["seconds"]*group) for r in block] for block in history["probe_blocks"]])
    costs=Costs(goals,hist)
    duration=costs.front_duration
    costs.front_duration=lambda a,b,n:move*duration(a,b,n)
    policy=dict(cfg["policy"],single_pass_camera=True,single_target=False,match_field_demand=True,commissioned=True)
    permission=Intention(order=order,on_survey=True,on_finish=True)
    state=State(order,{},order[0],0.,cfg["deadline"]-30,cfg["per_arm"]-1,3,
                cfg["motion_budget"]-10,verified_finish=True,collective_tails=((),))
    base=whole(state,costs,policy,permission,"flexed")
    adjusted=adjust(base,state,costs,policy)
    results={k:price(adjusted,state,costs,policy,k) for k in ("each","together")}
    if not all(x.get("comparison",{}).get("supported") and x["why"]!="calculation-limit"
               for x in results.values()):
        raise ValueError("Unsupported timing stratum")
    a=results["each"]
    hold=a["motion_and_spares_s"]
    return dict(scene=cfg["transfer"]["scene"],direction=order[0],movement_factor=move,
                single_factor=single,group_factor=group,protected_motion_s=hold,
                spare_s=3*median(costs.shots),reference_lower_s=a["single_reference_s"],
                required_hold_below_s=hold+a["gain_s"]-policy["margin"],
                old=adjusted["selected"],
                choices={k:dict(selected=v["selected"],alternative_gain_s=v["gain_s"],
                                worst_group=v["comparison"]["options"][k]["scores"]
                                [v["comparison"]["alternative"]]["worst_gain_group"])
                         for k,v in results.items()})


def evaluate_all():
    history=frozen()
    results=[]
    for scene in ("warehouse","campus"):
        cfg=next(config(n) for n in GROUPS if config(n)["transfer"]["scene"]==scene
                 and config(n)["transfer"].get("scope")=="all")
        for reverse in (False,True):
            for shift in ({},{"move":.5},{"move":2.},{"single":.5},{"single":2.},{"group":.5},{"group":2.}):
                results.append(evaluate(cfg,history,reverse=reverse,**shift))
    return dict(assumption="Hypothetical valid grants, no observations, nominal home, 690 s and 230 motion seconds left.",
                scope="one-pass complete inventory only",sends=0,actual_missions=0,rows=results)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("out",type=Path)
    report=evaluate_all()
    write(parser.parse_args().out,report)
    for r in report["rows"]:
        if r["direction"]=="S1":
            print(r["scene"],r["movement_factor"],r["single_factor"],r["group_factor"],
                  round(r["protected_motion_s"],3),round(r["required_hold_below_s"],3),
                  " ".join(k+"->"+v["selected"] for k,v in r["choices"].items()))
