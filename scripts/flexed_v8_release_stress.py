"""Same signed survey reply, all tails after the proposed first position.

Report unknown routes and loss of the forecast overlap. The optimizer sees
only the prior, the real reply at the cut, the public sites and live budget.
Suffixes are stress tests and do not expand the controller's action rights.
"""
from argparse import ArgumentParser
from itertools import combinations,permutations
from pathlib import Path

from research.flexed_v8 import leg_transfer,many_released as mover
from research.flexed_v8.history import digest
from scripts.flexed_v8_same_receipt import review
from scripts.flexed_v8_diagnostics import write


def sensitivity(state,suggested,goals,history,opt):
    revised=dict(opt,transfer_motion=True)
    agenda=mover.available(state)
    rows=[]
    for suffix in permutations(agenda[1:]):
        order=agenda[:1]+suffix
        proof=mover.booking(state,order,revised)
        data=mover.estimate(state,suggested,order,history,goals,revised)
        row=dict(order=list(order),reserve=proof,why=data["why"],missing=data.get("missing",[]),
                shifts=data.get("transfers",[]),cases=[])
        if data["why"]=="measured" and proof["ok"]:
            local=[i for i,k in enumerate(data["unconfirmed_jumps"]) if not k]
            for size in range(len(local)+1):
                for drop in combinations(local,size):
                    d=mover.estimate(state,suggested,order,history,goals,revised,withhold=drop)
                    if d["why"]!="measured":
                        raise ValueError("Removed overlap changed motion support")
                    row["cases"].append(dict(disabled=[order[i]+">"+order[i+1] for i in drop],
                        gain_s=d["conditional_gain_s"],conservative_s=d["gain_s"],price=d["pricing_rule"],
                        survives=d["conditional_gain_s"]>opt["margin"],both=d["sensitivities"]))
        rows.append(row)
    return dict(variants=rows,feasible=sum(r["reserve"]["ok"] for r in rows),
        priced=sum(bool(r["cases"]) for r in rows),scope="Provisional prices, no downstream instruction assumed observed.")


def estimate(state,suggested,goals,history,opt,mode):
    selected=mover.choose(state,suggested,goals,history,dict(opt,transfer_motion=True),mode)
    if mode=="flexed":
        selected["comparison"]=sensitivity(state,suggested,goals,history,opt)
    return selected


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rows=review(args.label,estimate)
    write(args.out,dict(rows=rows,source=digest(Path(__file__)),movement=digest(Path(leg_transfer.__file__)),
                comparison=digest(Path(mover.__file__)),scope="No simulation or model request, no efficacy claim."))
    for r in rows:
        print(r["arm"],r["reason"],r.get("choices"))
        if "prices" in r:
            c=r["prices"]["experience"]["comparison"]
            print(c["feasible"],c["priced"])
            for s in c["variants"]:
                print(s["order"],s["missing"],[round(k["gain_s"],4) for k in s["cases"]])
