"""Offline §IV ablation. The unsafe one-at-a-time variant is never dispatched.

Use the same registered four-site camera and the feasible singleton offers
as the controlled task comparison. A branch with no remaining trigger is
included if compatible. All primary obligations stay mandatory. Vary only
the balance available immediately before reserving the first image read.
"""
from argparse import ArgumentParser
from csv import DictWriter
from pathlib import Path

from research.flexed_v8.conditional_choice import Prefix,candidates,local_order,reserve
from research.flexed_v8.inspection import stations
from research.flexed_v8.paired_choice import Plan,Window
from scripts.flexed_v8_material_protocol import trial,controls,RECEIPT_GROUPS


def rows():
    for n in (*RECEIPT_GROUPS,56):
        cfg=trial(n)
        setup=controls(cfg)
        spec=setup["inspection"]
        opt=setup["policy"]
        front=tuple("S%d"%i for i in range(1,5))
        side=tuple("D%d"%i for i in range(1,5))
        dual=getattr(spec,"pair_sources",False)
        named=getattr(spec,"single_target",False)
        plan=Plan(front,side,False,False,True,True,True,named,(),"first",
                  spec.collective,not dual,follow_implicit=True,width_implicit=True)
        allowed=front+(side if dual else side[:1] if getattr(spec,"precollect",False) else ())
        g=dict(stations(cfg["transfer"]["scene"],4),H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
        group=plan.next({})
        worlds=list(plan.active_bits({}))
        paths=[plan.route({},w,False) for w in worlds]
        options=(Prefix("W"),)+candidates(plan,group,{},paths,allowed,front[0],False,(),opt)
        for prefix in options:
            chosen=local_order(plan,group,prefix,opt)
            routes={chosen.route({},w,prefix.later) for w in worlds}
            # The ablated test admits only worlds with at most one follow
            # at a time, then combines these separate feasibility verdicts.
            single={r for r in routes if sum(k in side for part in r for k in part)<=1}
            if not single or not all(v[0]==group for v in routes):
                raise ValueError("Different first question or unsupported control")
            mandatory=max(len(tour) for tour in routes)
            for sends in range(1,cfg["per_arm"]):
                state=Window(front[0],690.,230.,sends,True)
                safe=reserve(routes,state,g,opt,prefix)
                weak=reserve(single,state,g,opt,prefix)
                if safe["ok"] and (not weak["ok"] or safe["sends"]<mandatory or mandatory>sends):
                    raise ValueError("Inconsistent proof")
                yield dict(group=n,prefix=prefix.label,balance=sends,
                           worlds=len(routes),single_paths=len(single),longest_service_chain=mandatory,
                           joint_calls=safe["sends"],single_calls=weak["sends"],
                           full=bool(safe["ok"]),independent=bool(weak["ok"]),
                           discrepancy=bool(weak["ok"] and not safe["ok"]),
                           infeasible_even_without_repair=bool(weak["ok"] and mandatory>sends))


def summary(data):
    for n in sorted({v["group"] for v in data}):
        a=[r for r in data if r["group"]==n]
        def counts(c):
            return [sum(r[k] for r in c) for k in
                    ("full","independent","discrepancy","infeasible_even_without_repair")]
        print(n,len(a),counts(a),"balance 13",counts([r for r in a if r["balance"]==13]))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--table",type=Path)
    args=p.parse_args()
    data=list(rows())
    summary(data)
    if args.table:
        with args.table.open("x",newline="") as f:
            w=DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(data)
