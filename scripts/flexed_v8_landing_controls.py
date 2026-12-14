"""All nine old x newly released pairs in a complete synthetic controller.

No network. No passage of the hidden answer vector to any decision rule.
This is a coverage and consistency check, not an elapsed-time comparison.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path

from research.flexed_v8.referee import read
from research.flexed_v8.history import digest
from scripts.flexed_v8_rejoin_controls import check
from scripts.flexed_v8_diagnostics import write

TREATMENTS=("repeat","nearest","home-last","previous","paired",
           "closed-previous","closed-paired","closed-nearest")


def trial(h,i,j,k,*,parts=False):
    earlier=tuple(idx==i for idx in range(1,4))
    later=tuple(idx==j for idx in range(4,7))
    closed=k.startswith("closed-")
    activate=k in ("paired","closed-paired","closed-nearest")
    overrides=dict(uniform_pair_policy=activate,pair_read_clocks=activate,price_directed_parts=parts and activate,
                   nearest_only=k=="closed-nearest",price_future_order=k!="closed-previous")
    new="as-coded" if closed else "flexed" if k in ("previous","paired") else k
    v=check(h,"repeat",older=earlier,tail=later,mode="flexed" if closed else "without-history",
            arrival=new,overrides=overrides,challenge=True)
    order=[d for d in v["order"] if d.startswith("D")]
    notes=v.get("normal_checks" if closed else "landing",[])
    status="no-decision" if not notes else notes[0]["why"]
    cert=notes[0] if notes else {}
    proof=cert.get("price",{})
    old="D"+str(i)
    if (v.get("complete") and (v.get("rejected") or (not closed and
              (v["order"][6]!="via-S4" or len(v["landing"])!=1)) or
               v["raw_target"]!=old or set(order)!={old,"D"+str(j)} or len(order)!=2
               or v["observed_target"]!=order[0] or order[0]!=cert.get("selected")
               or v["order_applied"] and len(v.get("challenges",()))!=13)):
        raise ValueError("Unmatched successful controller intervention "+str((i,j,k,status,v.get("rejected"))))
    return dict(old=i,new=j,arm=k,complete=v["complete"],first=order[0] if order else None,
                changed=bool(order and order[0]!=old),reason=status,
                measured=proof.get("why")=="measured",gain=proof.get("gain_s"),
                family="paired" if "credited_leg" in proof else "envelope" if proof else None,
                whole=v["order"],step3=v.get("waiting",()),ms=1000*cert.get("compute_s",0.),
                questions=v["calls"],failure=v.get("error"),audit_error=v.get("rejected"),
                challenges=v.get("challenges",[]))


def run(h,*,parts=False):
    rows=[]
    for i,j in product(range(1,4),range(4,7)):
        for k in TREATMENTS:
            rows.append(trial(h,i,j,k,parts=parts))
    adverse=[]
    for key in ("same","same-urgent","same-revoked","withdraw","urgent","cancel-order",
                "late","changed-map","unavailable","in-flight","reissue","twice","local","missing","one-time"):
        v=check(h,key,older=(False,False,True),arrival="flexed",grant=key!="one-time",
             overrides=dict(uniform_pair_policy=True,pair_read_clocks=True),challenge=True)
        if v.get("rejected") or (v["order_applied"] and len(v.get("challenges",()))!=13):
            raise ValueError("Decision audit failed")
        adverse.append(v)
    return dict(rows=rows,adverse=adverse,price_directed_parts=parts,
        versions={str(p):digest(p) for p in (Path(__file__),Path("scripts/flexed_v8_rejoin_controls.py"),
                  *sorted(Path("research/flexed_v8").glob("*.py")))},
        scope="Synthetic responses and images only. Conditional rules after the fixed early leg and "
              "unmodified closed decision logic separate. Each ID follows an observed release. No online grades.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("prior",type=Path)
    p.add_argument("--parts",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    arg=p.parse_args()
    if arg.out.exists():
        p.error("Need unused path")
    data=run(read(arg.prior),parts=arg.parts)
    write(arg.out,dict(data,prior=digest(arg.prior)))
    for k in TREATMENTS:
        q=[r for r in data["rows"] if r["arm"]==k]
        print(k,sum(r["complete"] for r in q),sum(r["changed"] for r in q),Counter(r["reason"] for r in q),
              round(max(r["ms"] for r in q),3))
    print("Stress",sum(q["complete"] for q in data["adverse"]),len(data["adverse"]))
