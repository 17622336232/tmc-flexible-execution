"""Matched replay of the second cohort's first programs, with synthetic replies.

No transcript is an answer to any new image. The only model output
replayed is the actual first planning turn at H, before observation.
We perturb the optional preferred width in a separate control, never
in the original trials. Rerunning a paper program uses the independent
BT or MiniSpec interpreter. No alternate simulated native replan.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean
from math import isfinite
import sys

from research.flexed_v8.reference import MiniSpec
from scripts.flexed_v8_field_protocol import GROUPS,SOURCES,BASE,BANK,study,controls,calibrate,read
from scripts.flexed_v8_material_protocol import mission_costs
from scripts.flexed_v8_program_control import paper,entry,PHASES,DUOS,Camera,prior,masks
from scripts.flexed_v8_body_history import Calendar,archive
from scripts.flexed_v8_material_ablation import run
from scripts.flexed_v8_cohort_report import save_table

ARMS=("srdrone","typefly","frozen-flexed","explicit-each","explicit-together","group-only","wait-each")


def engine():
    path=os.environ.get("FLEXED_PYTHON310") or (sys.executable if sys.version_info>=(3,10)
         else str(Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"))
    return MiniSpec(None,path)


def proposal(cfg,work,arm):
    value=deepcopy(work)
    # Only the two choices available at the initial planning turn. A
    # named target retains its stopping rule, without a forced full sweep.
    if arm in ("explicit-together","group-only") and cfg["transfer"].get("scope")!="one":
        value["work"]["on_read"]="together"
    elif arm in ("explicit-each","wait-each"):
        value["work"]["on_read"]="each"
    return value


def replay(n,bits,profile,arm,offer,h,calendar,*,experiment=None,watch=None,clock_class=Camera):
    cfg=study(n)
    opts=controls(cfg)
    events=[]
    cams=[]
    class Frozen(clock_class):
        measured=True
        def request(self,prompt,data,images):
            if not self.calls and not self.dispatch_signal:
                if (data["authorized_task"]!=cfg["instruction"] or data["records"]
                        or data["geometry"]["station"]!="H" or len(images)!=1):
                    raise ValueError("Not the same initial program")
                self.calls=1
                self.env.now=self.slot()
                return proposal(cfg,offer,arm)
            return super().request(prompt,data,images)
    def start(body):
        calendar.install(body)
        cam=Frozen(body,opts["inspection"],bits,PHASES[profile],duo=DUOS[profile])
        cams.append(cam)
        return cam
    mode="wait" if arm in ("wait-each","group-only") else "full"
    extras=dict(disable_grouping=arm!="frozen-flexed")
    if experiment:
        extras.update(experiment)
    r=run(n,bits,PHASES[profile][0],mode,h,recording=start,examine=events.extend,extras=extras)
    cam,=cams
    width=cam.widths[0]
    if arm in ("explicit-together","group-only","explicit-each","wait-each"):
        if width!=(4 if proposal(cfg,offer,arm)["work"].get("on_read")=="together" else 1):
            raise ValueError("No proof of issued intervention")
    if not set(cam.final_exposures)<=set(cam.accepted):
        raise ValueError("Unobserved or lost fact")
    if watch:
        watch(events,cam)
    return dict(complete=True,first_width=width,best_first_s=r["elapsed"],
                **{k:r[k] for k in ("elapsed","wait","overlap","travel","calls","shots",
                                     "P","G","delayed","cpu_ms","expired")})


def scenario(n,arms=ARMS,*,profiles=PHASES,records=None):
    cfg=study(n)
    source=SOURCES[GROUPS.index(n)]
    shots=list(archive()) if records is None else records
    plans={m:entry(n,m,protocol=study) for m in ("srdrone","typefly","flexed")}
    if any(key in plans["flexed"]["work"] for key in ("on_read","on_follow")):
        raise ValueError("Ambiguous omission experiment")
    h=prior(source,read(BANK))
    previous=calibrate(cfg,mission_costs(cfg,h),None)
    proc=engine() if "typefly" in arms else None
    try:
        for bits,profile in product(masks(source),profiles):
            for arm in arms:
                c=Calendar(shots,cfg["transfer"]["scene"])
                if arm in ("srdrone","typefly"):
                    outcome=paper(n,arm,bits,profile,plans[arm],proc,previous,None,protocol=study,
                                  rules=controls,install=c.install)
                else:
                    outcome=replay(n,bits,profile,arm,plans["flexed"],h,c)
                record=dict(group=n,mask="".join(str(int(b)) for b in bits),phase=profile,arm=arm,
                            missing_steps=c.stats["fallbacks"],sparse_steps=c.stats["sparse"])
                yield dict(record,**outcome)
    finally:
        if proc:
            proc.close()


def summary(rows):
    seen={(v["group"],v["mask"],v["phase"],v["arm"]):v for v in rows}
    want={(n,"".join(str(int(x)) for x in bits),p,a)
          for n,s in zip(GROUPS,SOURCES) for bits,p,a in product(masks(s),PHASES,ARMS)}
    if len(rows)!=len(seen) or set(seen)!=want:
        raise ValueError("Missing or duplicate conditioned trajectory")
    for v in rows:
        if type(v["complete"]) is not bool or v["complete"] and (
                not 1<=v["calls"]<=14 or not all(isfinite(v[k]) and v[k]>=0
                  for k in ("elapsed","wait","best_first_s","travel"))
                or v["elapsed"]<max(v["wait"],v["best_first_s"],v["travel"])
                or not 0<=v.get("cpu_ms",0)<float("inf")):
            raise ValueError("Invalid timing")
    for k,subset in (("overall",["all"]),("group",GROUPS),("phase",PHASES)):
        for key in subset:
            cells=[q for q in seen if (k=="overall" or key==q[0 if k=="group" else 2]) and q[-1]==ARMS[0]]
            common=[q[:-1] for q in cells if all(seen[q[:-1]+(arm,)]["complete"] for arm in ARMS)]
            for arm in ARMS:
                armrows=[seen[q[:-1]+(arm,)] for q in cells]
                sample=[seen[q+(arm,)] for q in common]
                def avg(items):
                    return round(mean(items),6) if sample else ""
                def time(r):
                    return r["elapsed"]+.001*r.get("cpu_ms",0.)
                yield dict(scope=k,value=key,arm=arm,total=len(cells),
                           supported=sum(r["complete"] for r in armrows),common=len(common),
                           four=sum(r["first_width"]==4 for r in armrows),
                           elapsed_s=avg(r["elapsed"] for r in sample),
                           with_cpu_s=avg(time(r) for r in sample),
                           ideal_stream_s=avg(r["best_first_s"]+.001*r.get("cpu_ms",0.) for r in sample),
                           wait_s=avg(r["wait"] for r in sample),calls=avg(r["calls"] for r in sample),
                           motion_s=avg(r["travel"] for r in sample),
                           extra_vs_frozen_s=avg(time(r)-time(seen[q+("frozen-flexed",)])
                                                 for q,r in zip(common,sample)),
                           faster=sum(time(r)<time(seen[q+("frozen-flexed",)])-.001 for q,r in zip(common,sample)),
                           local_expirations=sum(r.get("expired",0) for r in armrows),
                           missing_body_clocks=sum(r["missing_steps"] for r in armrows),
                           sparse_body_clocks=sum(r["sparse_steps"] for r in armrows))


def main():
    p=ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("--table",type=Path)
    a=p.parse_args()
    samples=list(archive())
    with a.raw.open("x",encoding="utf-8") as f:
        for n in GROUPS:
            for v in scenario(n,records=samples):
                print(json.dumps(v),file=f,flush=True)
            print("sealed controls",n,flush=True)
    with a.raw.open() as f:
        rows=[json.loads(s) for s in f]
    print("Unfinished first plans",Counter((r["group"],r["arm"]) for r in rows if not r["complete"]))
    if a.table:
        save_table(a.table,list(summary(rows)))


if __name__=="__main__":
    main()
