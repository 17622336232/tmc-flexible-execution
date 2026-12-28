"""Audit every service and deterministic reweighting of the two fixed programs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from math import fsum
from pathlib import Path
from scripts import flexed_v8_shift_trial as trial
from scripts.flexed_v8_shift_trial import prices, train, sealed, MODES
from scripts.flexed_v8_slot_series import identity
from scripts.flexed_v8_slot_report import as_transfer
from scripts.flexed_v8_compare_checks import issued

MAPPED = ("mapped-history", "mapped-flip", "mapped-proxy", "mapped-base")
FLIP = dict(zip(prices.REGIMES, ("base", "group-slow", "single-slow")))


def assignment(actions, n, regime, kind):
    if kind not in MAPPED or regime not in FLIP:
        raise ValueError("Not an approved price intervention")
    if n == 84:
        # Only the named task has the original stop-on-hit instruction.
        # This is an offline reference lookup, never the policy input.
        if (n, regime) in actions:
            raise ValueError("Cannot price the named sweep")
        return "stream"
    label = (FLIP[regime] if kind == "mapped-flip" else
             "base" if kind == "mapped-base" else regime)
    return actions[n,label]["proxy" if kind == "mapped-proxy" else "choice"]


def inspect():
    rows, wall = sealed(trial.TARGET, list(trial.tasks()), trial.signature())
    decisions = {(d["task"], d["history"]):d for d in prices.estimates()[1]}
    costs, openings = defaultdict(dict), defaultdict(set)
    details = defaultdict(Counter)
    for v in rows:
        a, n = v["arm"], v["task"]
        stress, name = v["phase"].split("/")
        summary = details[n,stress,a]
        summary["rows"] += 1
        costs[identity(v)[:-1]][a] = v
        if v["actual_requests"]:
            raise ValueError("Unexpected request")
        if not v["complete"]:
            summary["failed"] += 1
            continue
        if (not v["reviewed"] or v["legs"][-1] != "H" or v["calls"] > 14
                or v["elapsed"] > 720 or v["travel"] > 240):
            raise ValueError("Unverified termination")
        timed = v["clock_receipts"]
        if ([x[0] for x in timed] != v["observed"] or len(timed)+1 != v["calls"]
                or abs(6+sum(x[1] for x in timed) - v["overlap"] - v["wait"]
                       - v.get("cpu_hidden_ms",0)/1000) > 2.e-5):
            raise ValueError("Unreconciled time")
        for i, (g,d,w,h) in enumerate(timed):
            expected = trial.charge(n,v["phase"],g,v["observed"][:i])
            if (d,w,h) != expected:
                raise ValueError("Unsupported time")
        summary["interleaved"] += int(as_transfer(v["observed"]))
        summary["slow"] += sum(h for g,d,w,h in timed)
        summary["four"] += int(len(v["observed"][0])==4)
        if a not in ("srdrone","typefly"):
            issued(v)
            q = v["initial"]
            if q["why"] == "calculation-limit":
                summary["limit"] += 1
                if q["changed"] or q["selected"] != q["preferred"]:
                    raise ValueError("Changed after budget")
                continue
            if q["changed"] and (q["compute_s"] >= .040 or not q.get("price_key") or
                                 not all(q[k]["ok"] for k in trial.nx.guard.GUARDS)):
                raise ValueError("No lawful common route")
            if a == "flexed" and q["changed"]:
                vote = q["scores"]["survey"]
                if (not q["history_matched"] or not vote["accepted"] or
                        vote["gain_s"] <= .25 or vote["risk_delta"] > 0):
                    raise ValueError("Unaffordable change")
            expected = assignment(decisions,n,stress,"mapped-history") if a=="flexed" else a
            summary["different"] += int(v["width"] != (4 if expected=="survey" and n!=84 else 1))
            openings[n,stress,a].add((tuple(v["observed"][0]),tuple(q.get("return_order",())),
                                      q.get("price_key")))
    if len(openings)!=63 or any(len(v)!=1 for v in openings.values()):
        raise ValueError("Changed decision before observing different data")
    if len(costs)!=1470 or any(set(v)!=set(MODES) for v in costs.values()):
        raise ValueError("Unexpected coverage")
    for (n,m,f,phase),cell in costs.items():
        for mapped in MAPPED:
            arm = assignment(decisions,n,phase.split("/")[0],mapped)
            cell[mapped] = cell[arm]
    keys = ("rows","failed","interleaved","slow","four","limit","different")
    checks = [dict(task=n, history=s, method=a, **{k:v[k] for k in keys})
              for (n,s,a), v in sorted(details.items())]
    return costs, checks, wall


def weights(keys, design, clocks):
    """Equal tasks; equal timing sources within each task, then layout frequencies."""
    count = Counter(clocks.values())
    mass, by = {}, Counter()
    for key in keys:
        n, m, f, phase = key
        name = phase.split("/")[1]
        mass[key] = design[n][m] / count[clocks[name]]
        by[n] += mass[key]
    if not mass or any(v <= 0 for v in mass.values()):
        raise ValueError("No design mass")
    return {k:v/by[k[0]]/len(by) for k,v in mass.items()}


def aggregate(costs):
    design = {n:Counter(v) for n,v in train.lab.sim.design().items()}
    clocks = {k:v[0] for k,v in trial.held().items()}
    subsets = defaultdict(list)
    for key in costs:
        n,m,f,phase = key
        regime,clock = phase.split("/")
        for scope in ("all", "same-role"):
            if scope == "same-role" and n != clocks[clock]:
                continue
            for level in (0, n):
                for env in ("mix", regime):
                    subsets[scope,level,env].append(key)
    def score(row):
        return row["elapsed"] if row["complete"] else 720.
    for (scope, n, env), keys in sorted(subsets.items()):
        weight = weights(keys, design, clocks)
        for a in MODES + MAPPED:
            def avg(fn):
                return fsum(weight[k]*fn(costs[k][a],costs[k]["flexed"]) for k in keys)
            data = [costs[k][a] for k in keys]
            def metric(name):
                return avg(lambda v,_:v[name]) if all(name in v for v in data) else None
            yield dict(scope=scope,task=n,history=env,arm=a,rows=len(keys),
                       delivered=sum(r["complete"] for r in data),
                       total_s=avg(lambda r,_:score(r)),
                       savings=avg(lambda r,x:score(r)-score(x)),
                       faster=avg(lambda r,x:int(score(x)<score(r))),
                       time20=avg(lambda r,x:int(x["complete"] and r["complete"] and
                                               score(x)<=.8*score(r))),
                       wait=metric("wait"), calls=metric("calls"), travel=metric("travel"),
                       cpu_ms=metric("cpu_ms"), grouped=sum(len(r["observed"][0])==4 for r in data
                                                        if r.get("observed")),
                       P=metric("P"), G=metric("G"), adopted=metric("used"), early=metric("timely"),
                       limits=sum(r.get("initial",{}).get("why")=="calculation-limit" for r in data),
                       observed=a not in MAPPED)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("out",type=Path)
    dest = p.parse_args().out
    data, validation, clock = inspect()
    results = list(aggregate(data))
    for r in results:
        if not r["task"] and r["scope"]=="all":
            print(r["history"],r["arm"],r["delivered"],round(r["total_s"],3),r["limits"])
    train.save(dest,"CHECKS",validation)
    train.save(dest,"RESULTS",results)
    train.save(dest,"WALL",clock)
