"""Paired execution under every possible leading primary on the same row.

Only the leading move changes in the common offer. Other primary order and
released suffix follow the ordinary receiver. Synthetic return signals are
never exposed to the action selector. No real services or simulator world.
"""
from argparse import ArgumentParser
from csv import DictReader
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from research.flexed_v8 import receipt_swap
from scripts.flexed_v8_release_control import masks,prior,run,inspect,read,write,PHASES
from scripts.flexed_v8_material_ablation import Answers
from scripts.flexed_v8_release_reference import reverse
from scripts.flexed_v8_cohort_report import save_table


def saved(name):
    with Path("docs/FLEXED_V8_"+name+".csv").open(newline="") as f:
        return {(r["pattern"],float(r["service_s"]),float(r["upload_s"])):r
                for r in DictReader(f) if r["group"]=="65"}


def collect(activate):
    h=prior(65)
    current=receipt_swap.order_released
    sequential=saved("RELEASE_CONTROL")
    backward=saved("RELEASE_REVERSE")
    answer=Answers.request
    def offered(self,*a,**kw):
        response=answer(self,*a,**kw)
        if self.calls==1:
            response["action"]["goal"]=origin
        return response
    for origin,bits,(t,u) in product(("S1","S2","S3","S4"),masks(65),PHASES):
        key=("".join(str(int(b)) for b in bits),t,u)
        row=dict(origin=origin,pattern=key[0],seconds=t,upload=u,projections=0,redeemed=0,
                 next_attempts=0,proven=0,expired=0,found_route=0)
        if origin=="S1":
            x,y=sequential[key],backward[key]
            row.update(prior_s=float(x["new_s"]),prior_wait=float(x["new_wait"]),prior_route=x["new_route"],
                       fixed_s=float(y["reference_s"]),fixed_wait=float(y["reference_wait_s"]),
                       fixed_route=y["reference_route"])
        for tag,oracle in (("prior",current),("fixed",reverse),("new",activate)):
            if tag+"_s" in row:
                continue
            events=[]
            with patch.object(Answers,"request",offered),patch.object(receipt_swap,"order_released",oracle):
                v=run(65,bits,t,"full",h,extras=dict(schedule_released=True,certify_implicit=True),
                      upload=u,omit_order=True,examine=events.extend)
            trail=[x for x in events if x["event"]=="pair-follow"]
            if (not trail or trail[0]["served"]!=[origin] or v["P"] or
                    v["calls"]!=5+sum(bits) or t==u and v["G"]):
                raise ValueError("Unexpected initial action, question count or permission")
            row[tag+"_s"]=v["elapsed"]
            row[tag+"_wait"]=v["wait"]
            row[tag+"_route"]=" ".join(r["next"] for r in trail)
            row["expired"]+=v["expired"]
            if tag!="fixed":
                inspect(events)
            if tag=="new":
                alt=[e for e in events if e["event"]=="certified-alternative"]
                if len(alt)>1 or any(e["rejected"]["ok"] or not e["proof"]["ok"] or
                        e["branches"]!=15 or set(e["order"])!=set(e["original"])
                        or e["step"]!=2 for e in alt):
                    raise ValueError("Unsupported rescue")
                row["found_route"]=len(alt)
                row["cpu_ms"]=v["cpu_ms"]
                for e in events:
                    if e.get("stage")!="released-order" or not e.get("projected"):
                        continue
                    row["projections"]+=1
                    if e["selected"]!="reorder":
                        continue
                    p=e["projected"]
                    if (e["gain_s"]<=e["margin"] or e["risk_delta"]>0 or e["without_credit_s"]>e["margin"]
                            or p["target"]!=e["order"][1] or p["origin"]!=e["order"][0]):
                        raise ValueError("Unverified projection")
                    row["proven"]+=1
                    issued=[r for r in events if r["event"]=="advance" and r["step"]==e["step"]+1]
                    row["next_attempts"]+=int(any(x["step"]==e["step"]+1 and x["served"]==[p["origin"]]
                                               for x in trail))
                    row["redeemed"]+=int(any(x["site"]==p["target"] and x["origin"]==p["origin"] for x in issued))
        if not (sorted(row["prior_route"].split())==sorted(row["fixed_route"].split())
                ==sorted(row["new_route"].split())):
            raise ValueError("Different obligations")
        yield row


def report(rows):
    if len(rows)!=240 or len({(r["origin"],r["pattern"],r["seconds"]) for r in rows})!=240:
        raise ValueError("Missing controlled cases")
    for station in ("S1","S2","S3","S4","all"):
        a=[v for v in rows if station in ("all",v["origin"])]
        print(station,len(a),[round(mean(r[t+"_s"] for r in a),5) for t in ("prior","fixed","new")],
              [sum(r[k] for r in a) for k in ("found_route","projections","proven","redeemed","expired")],
              [(sum(r["new_s"]<r[t+"_s"] for r in a),sum(r["new_s"]>r[t+"_s"] for r in a))
               for t in ("prior","fixed")])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--table",type=Path)
    args=p.parse_args()
    def evaluate(plan,facts,later,frame,schema,costs,opt,**kw):
        return deployed(plan,facts,later,frame,schema,costs,dict(opt,forecast_released=True),**kw)
    deployed=receipt_swap.order_released
    if not args.read and not hasattr(receipt_swap,"future_window"):
        raise ValueError("Load the matched algorithm first")
    data=read(args.file) if args.read else list(collect(evaluate))
    if not args.read:
        write(args.file,data)
    report(data)
    if args.table:
        save_table(args.table,data)
