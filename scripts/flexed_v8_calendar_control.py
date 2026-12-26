"""Strong-prefix sensitivity on archived plans, with no model calls.

In the optimistic TypeFly bound the instruction can be free up to the
entire contiguous executable capture prefix. No additional credit is
given after the first visual request (one service slot).
"""
from argparse import ArgumentParser
from itertools import product
from statistics import mean
from pathlib import Path
from collections import Counter
import json,os,re,sys
from research.flexed_v8.referee import read,lines
from research.flexed_v8.reference import MiniSpec
from scripts.flexed_v8_program_control import (BANK,GROUPS,NAMES,PHASES,masks,study,prior,
                                               entry,paper,candidate,summarize,METHODS,ORDER_ARMS)
from scripts.flexed_v8_body_history import archive,Calendar
from scripts.flexed_v8_cohort_report import save_table

ARMS=("srdrone","typefly","same-width","matched")
PRICES=("median_s","high_s")


def optimistic(steps,result):
    if not result["complete"]:
        return None
    if re.fullmatch(r"(_[0-9]+=)?i\('[SD][1-6]'\);",steps[0]):
        return result["best_first_s"]
    # A chain of v commands can overlap the original stream, not just its
    # first command. Giving the whole stream away favours the comparator.
    prefix=0
    for statement in steps:
        if not re.fullmatch(r"v\('[SD][1-6]'\);",statement):
            break
        prefix+=1
    if prefix<2 or prefix>=len(steps) or not re.match(r"(_[0-9]+=)?p\(",steps[prefix]):
        raise ValueError("Unclassified TypeFly prefix")
    if not 0<=result["overlap"]<=6:
        raise ValueError("Unexpected concurrent service")
    return round(result["elapsed"]+result["overlap"]-6.,6)


def engine_instance():
    py=os.environ.get("FLEXED_PYTHON310") or (sys.executable if sys.version_info>=(3,10)
        else str(Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"))
    return MiniSpec(None,py)


def execute(n,arm,bits,profile,offers,interpreter,h,bank,cal,*,extras=None):
    if arm in ("srdrone","typefly"):
        row=paper(n,arm,bits,profile,offers[arm],interpreter,h,bank,install=cal.install)
        if arm=="typefly":
            row.update(ideal=optimistic(offers[arm][0],row))
    else:
        checks={}
        def log(events,cam):
            # Every delivered (key,id) must be the exact captured exposure,
            # never merely a later photograph of the same physical target.
            moves=[e for e in events if e["event"]=="advance" and e["selected"].startswith("P")]
            before=0
            accepted=0
            for e in moves:
                k=e["site"]
                a=next((v for v in events if v["event"]=="advance-photo" and
                        v["step"]==e["step"] and v["site"]==k),None)
                if a:
                    key=("S" if k.startswith("D") else "D")+k[1:]
                    timely=a["received"]<cam.returned[key]
                    before+=int(timely)
                    accepted+=int(timely and cam.final_exposures.get(k)==a["exposure"] and k in cam.accepted)
            checks.update(before=before,timely=accepted)
        opts=dict(independent_follow=True,strict_search_history=True)
        if extras:
            opts.update(extras)
        row=candidate(n,"unchanged" if arm=="same-width" else "supported-pair",bits,profile,
                      offers["flexed"],h,bank,options=opts,install=cal.install,watch=log)
        row.update(checks)
    return dict(group=n,task=NAMES[n],case="".join(str(int(v)) for v in bits),profile=profile,arm=arm,
                price=cal.price,**{k:cal.stats[k] for k in ("fallbacks","map_denials","measured","sparse","routed")},**row)


def key_of(v):
    return v["group"],v["case"],v["profile"],v["price"],v["arm"]


def rows(bank,clocks,identity,prices=PRICES,arms=ARMS,*,extras=None,subset=None):
    interp=engine_instance()
    try:
        stages=read(BANK)
        for n in GROUPS:
            h=dict(prior(n,stages),identity_bank=identity)
            offers={k:entry(n,k) for k in ("srdrone","typefly","flexed")}
            scene=study(n)["transfer"]["scene"]
            for mask,profile,price,arm in product(masks(n),PHASES,prices,arms):
                key=n,"".join(str(int(x)) for x in mask),profile,price,arm
                if subset is not None and key not in subset:
                    continue
                cal=Calendar(clocks,scene,price)
                try:
                    yield execute(n,arm,mask,profile,offers,interp,h,bank,cal,extras=extras)
                except Exception as exc:
                    raise RuntimeError((n,mask,profile,price,arm)) from exc
    finally:
        interp.close()


def summarize_calendar(items,prices=PRICES,arms=ARMS):
    by={(v["group"],v["case"],v["profile"],v["price"],v["arm"]):v for v in items}
    keys={(n,"".join(str(int(x)) for x in bits),profile,price,arm)
          for n in GROUPS for bits,profile,price,arm in product(masks(n),PHASES,prices,arms)}
    if set(by)!=keys or len(items)!=len(keys):
        raise ValueError("Unmatched temperature or hidden program loss")
    for arm in arms[2:]:
        for n in GROUPS:
            if len({v["first_width"] for v in items if v["group"]==n and v["arm"]==arm
                    and not v.get("expired")})>1:
                raise ValueError("Choice before observation appears to use future data")
    conditions=[("all","all")]+[("task",name) for name in NAMES.values()]+[("profile",p) for p in PHASES]
    for price,(attr,name) in product(prices,conditions):
        for arm in arms:
            samples=[v for v in items if v["price"]==price and v["arm"]==arm and (attr=="all" or v[attr]==name)]
            def alt(v,k):
                return by[v["group"],v["case"],v["profile"],price,k]
            full=[v for v in samples if all(alt(v,k)["complete"] for k in arms)]
            def avg(values):
                return round(mean(values),6) if full else ""
            def estimate(v,method):
                z=alt(v,method)
                # No CPU debit on either baseline. Burden the proposed
                # method with every measured decision, even if overlapped.
                return z["elapsed"]+z.get("cpu_ms",0)*.001
            def comparison(method,ideal=False):
                def difference(v):
                    a=alt(v,method)
                    return (a["ideal"] if ideal else estimate(v,method))-estimate(v,arm)
                delta=list(map(difference,full))
                key="max_stream" if ideal else method
                return {key+"_gain_s":avg(delta),key+"_wins":sum(x>1.e-5 for x in delta),
                        key+"_losses":sum(x< -1.e-5 for x in delta)}
            yield dict(price=price,scope=attr,group=name,method=arm,n=len(samples),supported=len(full),
                       unsupported=sum(not v["complete"] for v in samples),
                       **{k:avg(v[k] for v in full) for k in ("elapsed","wait","travel","calls","shots","overlap")},
                       charged_s=avg(estimate(v,arm) for v in full),
                       ideal_s=avg(v.get("ideal",v["elapsed"]) for v in full),
                       **{k:sum(v.get(k,0) for v in samples) for k in
                          ("fallbacks","map_denials","measured","sparse","routed","P","G","before","timely","expired")},
                       **comparison("srdrone"),**comparison("typefly"),**comparison("typefly",True))


def previous(base,added):
    cells=lines(base)+lines(added)
    list(summarize(cells,METHODS+ORDER_ARMS,"advisory-matched"))
    code={n:entry(n,"typefly")[0] for n in GROUPS}
    for r in cells:
        if r["arm"] in ("unchanged","supported-pair"):
            continue
        if r["arm"]=="typefly":
            r["ideal"]=optimistic(code[r["group"]],r)
        yield dict(r,price="formula",arm={"advisory-legacy":"legacy","advisory-matched":"matched"}.get(r["arm"],r["arm"]))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--path",type=Path)
    parser.add_argument("--read",action="store_true")
    parser.add_argument("--table",type=Path)
    parser.add_argument("--formula",action="store_true")
    parser.add_argument("--relink",type=Path,help="Preserve completed clocks and verify timely exposure joins")
    a=parser.parse_args()
    if a.formula:
        if a.path:
            parser.error("Only use archived results for formula controls")
        result=list(summarize_calendar(list(previous(a.root/"program01.jsonl",a.root/"order01.jsonl")),
                                        ("formula",),("srdrone","typefly","legacy","matched")))
    else:
        if not a.path:
            parser.error("Specify an unused file or --read")
        if not a.read:
            from scripts.flexed_v8_scalar_bank import checked
            from scripts.flexed_v8_search_history import history
            bank=checked(a.root/"paired-history.json")
            clocks=list(archive())
            ident=history()
            if read(a.root/"prior-motion.json")!=clocks or read(a.root/"search-history.json")!=ident:
                raise ValueError("Unsourced clocks")
            original=lines(a.relink) if a.relink else []
            subset=None
            if a.relink:
                list(summarize_calendar(original))
                subset={key_of(v):v for v in original if v.get("before")}
            with a.path.open("x") as out:
                for r in original:
                    if not r.get("before"):
                        print(json.dumps(r,allow_nan=False),file=out)
                for r in rows(bank,clocks,ident,subset=subset):
                    if subset:
                        old=subset[key_of(r)]
                        if any(old[k]!=r[k] for k in old if k not in ("cpu_ms","timely")):
                            raise ValueError("Charge and replay diverge")
                        r=dict(old,timely=r["timely"])
                    print(json.dumps(r,allow_nan=False),file=out,flush=True)
        result=list(summarize_calendar(lines(a.path)))
    if a.table:
        save_table(a.table,result)
    for r in result:
        if r["scope"]=="all":
            print(*(r[k] for k in ("price","method","supported","charged_s","ideal_s","max_stream_gain_s","expired")))
