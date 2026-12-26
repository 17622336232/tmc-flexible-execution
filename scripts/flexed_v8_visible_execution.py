"""Execute receipt-conditioned stock checks and test the live CPU boundary.

Use the same saved proposal prior to any survey and synthetic fresh
judgments at observable receipt. The ordinary stock comparison is unchanged.
A separate serial-primary intervention exposes intermediate observations.
"""
from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_receipt_harness import execute
from scripts.flexed_v8_width_control import (Camera,Calendar,DUOS,controls,prior,study,mission_costs,
           entry,calibrate,read,BANK,PHASES)
from scripts.flexed_v8_window_clocks import platform
from scripts.flexed_v8_context_measure import save

SITES=("S1","S2","S3","S4")


def source(n,clocks):
    cfg=study(n)
    h=prior(n-7,read(BANK))
    return cfg,calibrate(cfg,mission_costs(cfg,h),None),entry(n,"flexed",protocol=study),clocks


def stock(cfg,h,plan,clocks,counts,reduce,*,single=True,window=None,fixed_ms=None):
    setup=controls(cfg)
    setup["policy"].update(observation_reduction=reduce,require_write=True,disable_grouping=single,
                           verify_observation_claims=True)
    cal=Calendar(clocks,cfg["transfer"]["scene"])
    schema=setup["inspection"]
    counts=tuple(counts)
    if schema.op in ("all_max","all_min"):
        leader=(max if schema.op=="all_max" else min)(counts)
        required=tuple(v==leader for v in counts)
    elif schema.op=="lt" and schema.limit==3:
        required=tuple(v<3 for v in counts)
    else:
        raise ValueError("Unmatched task")
    durations=PHASES["ordinary"] if window is None else (4.5,4.5-window,6.5,6.5-window)
    class Stock(Camera):
        def request(self,prompt,data,images):
            if not self.calls:
                if (self.env.active!="H" or data.get("authorized_task")!=cfg["instruction"]
                        or data.get("records") or len(images)!=1):
                    raise ValueError("Different entry")
                self.calls=1
                self.env.now=self.slot()
                return deepcopy(plan)
            return super().request(prompt,data,images)
        def observation(self,k):
            if k.startswith("S"):
                return dict(box_count=counts[int(k[1:])-1])
            return super().observation(k)
    def start(body):
        cal.install(body)
        return Stock(body,schema,required,durations,duo=DUOS["ordinary"])
    def check(body,m,report,events):
        keys={r["object_id"]:r["evidence_image_id"] for r in report["records"]}
        need=m.required(keys,report["records"])
        if (set(keys)!=need or len(keys)!=len(m.asked) or len(keys)!=sum(m.widths)
              or set(keys)!=set(m.final_exposures) or any(v["event"]=="pair-handback" for v in events)
              or (single and any(k!=1 for k in m.widths))):
            raise ValueError("Changed, unsupported or incomplete controller")
        guards=[e["proof"] for e in events if e.get("stage")=="remaining"]
        if not all(g["ok"] for g in guards):
            raise ValueError("Uncertified live step")
        return dict(labels=len(keys)-4,width=m.widths[0],read=[k for k,pic in m.asked],
             branch_sum=sum(g["paths"] for g in guards),checks_s=[g["seconds"] for g in guards],
             proposals=[v["selected"] for v in events if v.get("stage")=="pending"])
    measurements=execute(cfg,setup,h,start,check,fixed_ms=fixed_ms)
    return dict(op=schema.op,labels_at=counts,active=reduce,**measurements,
                    missing=cal.stats["fallbacks"],thin=cal.stats["sparse"])


def exercise():
    measured=platform()
    for n in (81,87):
        args=source(n,measured)
        for i,counts in enumerate(product(range(1,5),repeat=4)):
            for active in (bool(i%2),not i%2):
                yield stock(*args,counts,active)
        print("completed",n,flush=True)


def cpu_stress():
    args=source(83,platform())
    for delay,window in product((0.,20.),(.001,.100)):
        r=stock(*args,(1,1,1,1),True,single=False,fixed_ms=delay,window=window)
        if r["width"]!=4 or r["thin"] or r["missing"]:
            raise ValueError("Unmatched CPU test")
        yield dict(cpu_per_check_ms=delay,window_ms=window*1000,calls=r["calls"],
                    moves=r["G"]+r["P"],cancelled=r["cancelled"],elapsed=r["elapsed"],
                    hidden_cpu_ms=r["cpu_hidden_ms"],cpu_ms=r["cpu_ms"],complete=r["complete"])


def review(rows):
    pairs={(r["op"],tuple(r["labels_at"]),r["active"]):r for r in rows}
    if (len(pairs)!=len(rows) or set(pairs)!=set(product(("all_max","all_min"),
            product(range(1,5),repeat=4),(False,True)))):
        raise ValueError("Unpaired observations")
    for op in ("all_max","all_min"):
        cases=[(a,pairs[m,counts,True]) for (m,counts,reduced),a in pairs.items() if m==op and not reduced]
        for a,b in cases:
            if (not a["complete"] or not b["complete"] or a["calls"]!=b["calls"]
                    or set(a["read"])!=set(b["read"]) or a["labels"]!=b["labels"]):
                raise ValueError("Changed check requirements")
        support=sum(not any(x["missing"] or x["thin"] for x in pair) for pair in cases)
        def avg(fn):
            return mean(fn(a,b) for a,b in cases)
        yield dict(op=op,pairs=len(cases),verified=support,
             fewer_branches=sum(b["branch_sum"]<a["branch_sum"] for a,b in cases),
             fewer_questions=sum(b["calls"]<a["calls"] for a,b in cases),
             changed_motion=sum(a["legs"]!=b["legs"] for a,b in cases),
             changed_PG=sum((a["P"],a["G"])!=(b["P"],b["G"]) for a,b in cases),
             old_paths=avg(lambda a,b:a["branch_sum"]),new_paths=avg(lambda a,b:b["branch_sum"]),
             old_s=avg(lambda a,b:a["elapsed"]) if support==len(cases) else None,
             new_s=avg(lambda a,b:b["elapsed"]) if support==len(cases) else None,
             old_cpu_ms=avg(lambda a,b:a["cpu_ms"]),new_cpu_ms=avg(lambda a,b:b["cpu_ms"]),
             process_delta_ms=avg(lambda a,b:b["process_ms"]-a["process_ms"])
                         if all("process_ms" in v for pair in cases for v in pair) else None,
             overrun=sum(r["clipped"] for pair in cases for r in pair))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    a=p.parse_args()
    if not a.read:
        with a.data.open("x",encoding="utf-8") as f:
            for r in exercise():
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    summary=list(review([json.loads(l) for l in a.data.read_text().splitlines()]))
    save(a.prefix,"EXTREMA",summary)
    print(summary)
