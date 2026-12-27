"""Whole-task check of a narrow, receipt-dependent timing fallback."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

from scripts import flexed_v8_mixed_compare as simulation,flexed_v8_live_slots as host
from scripts.flexed_v8_goal_trials import (agenda,setup,single,engine,SITES,root,
                                           digest,read,lines)
from scripts.flexed_v8_program_control import entry
from scripts.flexed_v8_first_goal import layout_checks,TwoViews
from scripts.flexed_v8_custody_prior import first_send
from scripts.flexed_v8_entry_pace import ARM,clocks,FULL
from scripts.flexed_v8_search_history import reader,events
from scripts.flexed_v8_material_protocol import controls as granted
from scripts.flexed_v8_field_protocol import common_controls
from scripts.flexed_v8_branch_trials import filled

LOCK="ed91156e4dc382616036a087ae2cac6deb8e1434a5aa8c0739bae79095596e8b"
TARGETS=(44,61,77,84)


def config(n):
    return read(root(n)/"registration.json")["config"]


def previous(n,sensor):
    edge=first_send(n)
    rows=[]
    layouts=[]
    counts=Counter()
    for number in FULL:
        if number==n:
            continue
        base=root(number)
        reg=read(base/"registration.json")
        cfg=reg["config"]
        spec=cfg["transfer"]
        if spec.get("scope")!="one" or spec.get("mode")!="paired" or first_send(number)>=edge:
            continue
        layout_checks(base,cfg)
        if max(clocks(base/m)[2] for m in ARM)>=edge:
            continue
        old=TwoViews.public(spec,cfg["instruction"])
        if not old.single_target or reader(old)!=reader(sensor) or reg["world"] in layouts:
            raise ValueError("Not independent or not a comparable instrument")
        layouts.append(reg["world"])
        for m in ARM:
            rows.extend(events(base/m,cfg,old,counts))
    return dict(events=rows,reader=reader(sensor),layouts=len(layouts))


def version(cfg):
    settings=common_controls(cfg,config(77))
    issued=granted(cfg)
    if issued["inspection"]!=settings["inspection"]:
        raise ValueError("Different task")
    settings["timing_scope"]=issued["timing_scope"]
    # Match this release's actual capability flags, without promoting
    # an offered order into a grant to reorder later stations.
    settings["policy"].update(independent_follow=settings["timing_scope"].independent_follow)
    return settings


@lru_cache(None)
def plans():
    if digest(Path("docs/FLEXED_V8_ROSTER_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed benchmark")
    result={84:setup()}
    # New physical clocks are the controlled environment only. The policy
    # receives the early frozen motion history and time-bounded service bank.
    cfg=filled()
    for n in TARGETS[:-1]:
        c=config(n)
        folder=root(n)
        layout_checks(folder,c)
        reg=read(folder/"registration.json")
        if reg["files"][str(c["history"])]!=digest(Path(c["history"])):
            raise ValueError("Changed earlier data")
        spec=version(c)["inspection"]
        bank=previous(n,spec)
        h=dict(read(c["history"]),identity_bank=bank,scalar_bank=None,
               leg_span=c["policy"]["leg_span"])
        offer=entry(n,"flexed",protocol=config)
        papers={k:entry(n,k,protocol=config) for k in ("srdrone","typefly")}
        opts=dict(verify_remaining=True,staged_quotes=True)
        result[n]=((c,h,offer,cfg[1]),cfg[-1],opts,papers)
    return result


def assignments():
    for n in TARGETS:
        methods=("on",) if n==84 else ("off","on","srdrone","typefly")
        for job in agenda(methods):
            yield (n,)+job


def trial(job,interp):
    n,m,f,t,arm=job
    params=plans()[n]
    a=arm if arm in ("srdrone","typefly") else "automatic"
    x=(m,f,t,a)
    def run(order):
        return single(x,interp,params=params,options=dict(roster_tail=arm=="on"),expected=order)
    if n==84:
        r=run(("S2","S1","S3","S4"))
    else:
        with patch.object(simulation,"study",config),patch.object(simulation,"controls",version), \
             patch.object(host,"controls",version):
            r=run(SITES)
    return dict(r,mask=m,fixture=f,phase=t,group=n,arm=arm)


def key(row):
    return tuple(row[k] for k in ("group","mask","fixture","phase","arm"))


def main(path,resume):
    plans()
    path.parent.mkdir(parents=True,exist_ok=True)
    tasks=list(assignments())
    prior=lines(path) if resume else []
    if [key(r) for r in prior]!=tasks[:len(prior)]:
        raise ValueError("Stale cells")
    if len(tasks)>len(prior):
        model=engine()
        try:
            with path.open("a" if resume else "x") as f:
                for job in tasks[len(prior):]:
                    print(json.dumps(trial(job,model),allow_nan=False),file=f,flush=True)
        finally:
            model.close()
    result=lines(path)
    print(digest(path),Counter((r["group"],r["arm"],r["complete"]) for r in result))
    print(Counter(r.get("reason") for r in result if not r["complete"]))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    main(args.path,args.resume)
