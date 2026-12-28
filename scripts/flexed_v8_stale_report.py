"""Evidence-limited responsiveness, not an assertion about a real multi-image sensor."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from math import fsum
from pathlib import Path
from scripts import flexed_v8_stale_trial as ex
from scripts import flexed_v8_template_report as base
from scripts.flexed_v8_shift_report import weights
from scripts.flexed_v8_compare_checks import issued

MODES = ("keep","after-one","after-two")


def checked(row):
    if row["actual_requests"]:
        raise ValueError("External request")
    if not row["complete"]:
        return
    issued(row)
    logged = []
    for q in row.get("compression",()):
        if q["why"]=="joint-limit" and q["selected"]=="keep":
            continue
        index = q["step"]-2
        visible = row["clock_receipts"][:index]
        if (index not in (1,2) or q["visible"]!=list(ex.SITES[:index]) or
                q["issued"]!=list(ex.SITES[index:]) or not q["reference"]["ok"] or
                not q["proof"]["ok"] or len(q["known_times"])!=index or q["layout_count"]<4):
            raise ValueError("Inconsistent proof or evidence")
        for i,((g,d,u,h),(w,r)) in enumerate(zip(visible,q["known_times"])):
            if g!=[ex.SITES[i]] or abs(w-u)+abs(r-(d-u))>1.e-6:
                raise ValueError("Charged a future service")
        if q["selected"]=="join":
            if (row["task"]==84 or row["observed"][index]!=q["issued"] or q["algorithm_ms"]>.040*1000):
                raise ValueError("Unissued or over-budget join")
            logged.append(index)
    issued_suffixes = []
    for j,(g,d,u,h) in enumerate(row["clock_receipts"]):
        if (g!=row["observed"][j] or (d,u,h)!=ex.charge(row["task"],row["phase"],g,row["observed"][:j])):
            raise ValueError("Unregistered charge")
        if g[0].startswith("S") and len(g)>1:
            issued_suffixes.append(j)
    if logged!=issued_suffixes or len(logged)>1:
        raise ValueError("Missing actual intervention")
    return logged[0] if logged else 0


def compare_prefix(data):
    # A repeated and an isolated delay have equal first results and
    # times. Verify both the visible reading and the next decision.
    pairs = defaultdict(Counter)
    for (n,m,f,phase),cell in data.items():
        env,t = phase.split("/")
        if env!="isolated":
            continue
        alt = data[n,m,f,"single-slow/"+t]
        for a,r in cell.items():
            other = alt[a]
            summary = pairs[n,a]
            summary["rows"]+=1
            if not r["complete"] or not other["complete"]:
                summary["unavailable"]+=1
                continue
            if r["clock_receipts"][0]!=other["clock_receipts"][0]:
                raise ValueError("Wrong delay coupling")
            def decision(v):
                return [(x["selected"],x["at"],x["stage"]) for x in v["decisions_live"] if x["step"]==2]
            if decision(r)!=decision(other) or r["joined"]==1 and other["joined"]!=1 or (
                    r["joined"]!=1 and other["joined"]==1):
                summary["different"]+=1
            else:
                summary["same"]+=1
    return [dict(task=n,arm=a,**{k:v[k] for k in ("rows","unavailable","same","different")})
            for (n,a),v in sorted(pairs.items())]


@lru_cache(None)
def series():
    runs,wall = ex.sealed(ex.RESULT,list(ex.tasks()),ex.signature())
    retained = [dict(r,arm="keep") for r in base.revised()[0] if r["arm"]=="group-slow"]
    data = defaultdict(dict)
    for r in runs+retained:
        k = ex.identity(r)[:-1]
        if r["arm"] in data[k]:
            raise ValueError("Duplicate assignment")
        index = checked(r)
        if index and r["arm"]!=MODES[index]:
            raise ValueError("Wrong decision time")
        data[k][r["arm"]] = dict(r,joined=index)
    if len(data)!=1470 or any(set(v)!=set(MODES) for v in data.values()):
        raise ValueError("Incomplete comparison")
    return data,wall


def stats(data,methods):
    distribution = {n:Counter(v) for n,v in ex.lab.sim.design().items()}
    clocks = {k:v[0] for k,v in ex.timing.held().items()}
    def elapsed(r):
        return r["elapsed"] if r["complete"] else 720.
    for scope in ("all","same-role"):
        for phase in ex.CONDITIONS:
            matched = [k for k in data if k[3].startswith(phase+"/") and
                       (scope=="all" or k[0]==clocks[k[3].split("/")[1]])]
            for n in [0]+sorted({k[0] for k in matched}):
                keys = [k for k in matched if n in (0,k[0])]
                w = weights(keys,distribution,clocks)
                for policy in methods:
                    def avg(fn):
                        return fsum(w[k]*fn(data[k][policy],data[k]["keep"]) for k in keys)
                    rows = [data[k][policy] for k in keys]
                    def measure(label):
                        return avg(lambda r,old:r[label]) if all(label in r for r in rows) else None
                    yield dict(scope=scope,task=n,phase=phase,arm=policy,rows=len(rows),
                      successes=sum(r["complete"] for r in rows),total_s=avg(lambda r,o:elapsed(r)),
                      wait=measure("wait"),travel=measure("travel"),calls=measure("calls"),
                      saved=avg(lambda r,o:elapsed(o)-elapsed(r)),cpu_ms=measure("cpu_ms"),
                      joins=sum(bool(v["joined"]) for v in rows),
                      after1=sum(v["joined"]==1 for v in rows),after2=sum(v["joined"]==2 for v in rows),
                      changes_faster=sum(bool(v["joined"]) and elapsed(v)<elapsed(data[ex.identity(v)[:-1]]["keep"])
                                     for v in rows))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("output",type=Path)
    prefix = p.parse_args().output
    data,wall = series()
    checks = compare_prefix(data)
    values = list(stats(data,MODES))
    for name,items in (("UPPER",values),("PREFIX",checks),("WALL",wall)):
        ex.bank.train.save(prefix,name,items)
    for v in values:
        if not v["task"] and v["scope"]=="all":
            print(v["phase"],v["arm"],v["successes"],v["joins"],round(v["total_s"],2))
    print("different first prefixes",sum(v["different"] for v in checks))
