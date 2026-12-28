"""Anonymous matched simulator costs, kept separate from controller inputs.

The private loader verifies the original journals. Everything else uses the
Python standard library and the public numerical tables only. No scheduler
or trial imports this evaluator.
"""
import argparse
import csv
from collections import Counter
from hashlib import sha256
from math import fsum
from pathlib import Path
from statistics import mean
from scripts import flexed_v8_cross_version as archive

LOCK = "97222e993b78d09978aca440a8d6207f38f3ca0942f70a23573255642b3e4db7"
METHODS = ("flexed","srdrone","typefly","ideal","survey","stream","return_sr","return_tf")
FIELDS = ("passed","cost","wait","calls")
INDEX = ("task","case","clock","weight","eligible","mergeable")
COLUMNS = INDEX + tuple(m+"_"+f for m in METHODS for f in FIELDS)
TASKS = tuple(range(81,88))
K = 720.


def opening_status(row):
    """Return support, recommendation and dispatch as three different facts."""
    plan = row["initial"]
    feasible = all(plan.get(k,{}).get("ok") for k in ("stream","proof","reference"))
    support = bool(plan.get("historical") and feasible and plan.get("training_source"))
    chosen = bool(plan.get("changed") and plan.get("selected")=="together")
    sent = bool(row.get("observed") and len(row["observed"][0])==4)
    return support, chosen, sent


def approved_80(row):
    """The two available columns cover only this historical split.

    Later catalogs can admit a program yet recommend the other branch.
    They require an additional complete, same-start alternative in the panel.
    """
    flags = opening_status(row)
    if len(set(flags)) != 1:
        raise ValueError("Unrepresented supported or issued alternative")
    return int(flags[0])


def private_rows():
    from scripts import flexed_v8_peer_order as compare
    if sha256((archive.BASE/"FLEXED_V8_OFFLINE_ENVELOPE.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Changed sensitivity plan")
    ordinary = compare.role.fair.verified()[0]
    limited = {compare.identity(r)[:-1]:r for r in compare.role.checked()[0] if r["arm"] == "shape-80"}
    variants = compare.sealed(compare.TARGET, list(compare.tasks()), compare.signature())[0]
    swap = {compare.identity(r):r for r in variants}
    if len(ordinary) != 490 or set(ordinary) != set(limited) or len(swap) != 560:
        raise ValueError("Unmatched private panel")
    distribution = {n:Counter(m) for n,m in compare.sim.design().items()}
    clocks = {k:v[0] for k,v in compare.base.environment.held().items()}
    names = {x:i+1 for i,x in enumerate(sorted(set(clocks.values())))}
    if len(names) != 3 or len(clocks) != 5:
        raise ValueError("Wrong set of measurement sources")
    mass = compare.weights(list(ordinary), distribution, clocks)
    # Never publish branch labels. Number the synthetic cases only.
    counter = Counter()
    for key in sorted(ordinary):
        n, _, _, phase = key
        counter[n] += 1
        clock = names[clocks[phase.split("/")[1]]]
        a = ordinary[key]
        b = limited[key]
        cell = dict(a, ideal=a["flexed"], flexed=b)
        for method, dest in zip(compare.PEERS, ("return_sr","return_tf")):
            tag = "reverse-"+method
            if (n,tag) in compare.supported():
                other = swap.pop(key+(tag,))
                compare.check(other,a[method])
                cell[dest] = other
            else:
                cell[dest] = a[method]
        if set(cell) != set(METHODS):
            raise ValueError("Methods missing")
        row = dict(task=n, case=counter[n], clock=clock, weight=mass[key],
                   eligible=approved_80(b), mergeable=approved_80(a["flexed"]))
        for mode in METHODS:
            r = cell[mode]
            if (r["actual_requests"] or not compare.base.same(r) or
                    r["complete"] and (not r["reviewed"] or r["legs"][-1]!="H"
                    or r["calls"] != 1+len(r["observed"]))):
                raise ValueError("Different endpoint or clock")
            values = int(r["complete"]), r["elapsed"] if r["complete"] else K, r["wait"], r["calls"]
            row.update((mode+"_"+f,v) for f,v in zip(FIELDS,values))
        yield row
    if swap:
        raise ValueError("Unexpected order adjustment")


def write(path, rows, headers):
    with path.open("x",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract(path):
    data = list(private_rows())
    write(path, data, COLUMNS)
    print("cost rows",len(data),"programs per row",len(METHODS),"additional requests",0)


FINGERPRINT = "a6926b0831252918d8ccc5e9966ec1b8ff7db58cb6f55ba2459dd53a11ee408a"
COMPARATORS = ("srdrone","typefly","return_sr","return_tf")


def read_panel(directory=archive.BASE):
    """Read only synthetic outcomes. Preserve all methods in each matched row."""
    path = directory/"FLEXED_V8_OFFLINE_COSTS.csv"
    if sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest() != FINGERPRINT:
        raise ValueError("Changed numerical panel")
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames) != COLUMNS:
            raise ValueError("Unexpected measurement columns")
        data = [{k:float(v) if k=="weight" or k.endswith(("_cost","_wait")) else int(v)
                 for k,v in r.items()} for r in reader]
    if len(data) != 490 or len({(r["task"],r["case"]) for r in data}) != 490:
        raise ValueError("Unmatched conditions")
    for r in data:
        if (r["task"] not in TASKS or r["clock"] not in (1,2,3) or not 0 < r["weight"] < 1
                or not 0 <= r["eligible"] <= r["mergeable"] <= 1):
            raise ValueError("Invalid matched sample")
        for m in METHODS:
            if (r[m+"_passed"] not in (0,1) or not 1 <= r[m+"_calls"] <= 14
                    or not 0 <= r[m+"_wait"] <= r[m+"_cost"] <= K
                    or not r[m+"_passed"] and r[m+"_cost"] != K):
                raise ValueError("Invalid endpoints")
        for m,a in zip(COMPARATORS[2:],COMPARATORS[:2]):
            if r[m+"_calls"] != r[a+"_calls"] or abs(r[m+"_wait"]-r[a+"_wait"]) > .00001:
                raise ValueError("Return variant changed workload")
    for n in TASKS:
        panel = [r for r in data if r["task"] == n]
        for k in ("eligible","mergeable"):
            if len({r[k] for r in panel}) != 1:
                raise ValueError("Future-dependent opening switch")
        for group in (1,2,3):
            if abs(fsum(r["weight"] for r in panel if r["clock"]==group)-1/21) > 1e-10:
                raise ValueError("Unbalanced clock or task weight")
    return data


def weighted(rows, fn):
    mass = fsum(r["weight"] for r in rows)
    if mass <= 0:
        raise ValueError("Empty subset")
    return fsum(r["weight"]*fn(r) for r in rows)/mass


def metric(rows, arm, k="cost"):
    return weighted(rows, lambda r:r[arm+"_"+k])


def verify_panel(rows, role, changed):
    """Check both the full design and the matched-source subgroup."""
    def equals(a,b):
        if not abs(a-float(b)) <= .000002:
            raise ValueError("Table and anonymous panel disagree")
    for scope in ("all","same-role"):
        group = rows if scope=="all" else [r for r in rows if r["task"] == (83,85,86)[r["clock"]-1]]
        for n in [0]+sorted({x["task"] for x in group}):
            cells = [r for r in group if n in (0,r["task"])]
            for m in METHODS[:6]:
                target = role[scope,n,m]
                equals(len(cells),target["rows"])
                equals(sum(r[m+"_passed"] for r in cells),target["success"])
                for field in ("cost","wait","calls"):
                    equals(metric(cells,m,field),target["total_s" if field=="cost" else field])
            if scope == "all":
                for baseline, extra in zip(COMPARATORS[:2],COMPARATORS[2:]):
                    equals(metric(cells,extra),changed[n,baseline]["return_s"])
                    equals(sum(r[extra+"_passed"] for r in cells),changed[n,baseline]["success"])
                for m,key in (("flexed","eligible"),("ideal","mergeable")):
                    equals(sum(r[key] for r in cells),role[scope,n,m]["grouped"])


def upper(rows, owner):
    """Best possible cost within recorded actions, never returned to a policy.

    If the policy had approval to merge, it actually merged. Its other
    option is the recorded streaming control. No auxiliary camera override
    or hindsight retry, and never use the other user's action or reply.
    """
    scope = {"flexed":"eligible","ideal":"mergeable"}[owner]
    for n in (0,*TASKS):
        cells = [r for r in rows if n in (0,r["task"])]
        def alternatives(x):
            return (x[owner+"_cost"],x["stream_cost"] if x[scope] else x[owner+"_cost"])
        by_type = []
        for i in sorted({r["task"] for r in cells}):
            panel = [r for r in cells if r["task"]==i]
            by_type.append(min(weighted(panel,lambda r:alternatives(r)[a]) for a in range(2)))
        actual = metric(cells,owner)
        floor = weighted(cells,lambda r:min(alternatives(r)))
        if not floor <= mean(by_type)+1e-7 <= actual+2e-7:
            raise ValueError("Inconsistent bounds")
        yield dict(policy=owner,task=n,rows=len(cells),delivered_s=actual,
                   hindsight_class_s=mean(by_type),hindsight_condition_s=floor,
                   max_saving_s=actual-floor,
                   stream_faster_mass=weighted(cells,lambda r:alternatives(r)[1]<alternatives(r)[0]),
                   lower_than_return_sr=floor<metric(cells,"return_sr"))


def pressure(rows, method, chance, *, shared=False):
    """Fatal shock only. A shared outage happens once, not once per call."""
    if method not in METHODS or not 0 <= chance <= 1:
        raise ValueError("Unsupported loss model")
    def chance_ok(x):
        count = 1 if shared else x[method+"_calls"]
        return x[method+"_passed"]*(1.-chance)**count
    return (weighted(rows,chance_ok),
            weighted(rows,lambda r:K-(K-r[method+"_cost"])*chance_ok(r)))


def recalculate(rows):
    bounds = [v for m in ("flexed","ideal") for v in upper(rows,m)]
    robustness = []
    for drop in (0,1,2,3):
        data = [r for r in rows if r["clock"]!=drop]
        for m in METHODS:
            row = dict(omitted_clock=drop,method=m,rows=len(data),total_s=metric(data,m),
                       wait_s=metric(data,m,"wait"),calls=metric(data,m,"calls"))
            for label,pairs in (("standard",COMPARATORS[:2]),("return",COMPARATORS[2:])):
                def test(sub):
                    return metric(sub,m)<min(metric(sub,b) for b in pairs)
                row[label+"_both_classes"] = sum(test([r for r in data if r["task"]==n]) for n in TASKS)
                row[label+"_both_mass"] = weighted(data,lambda r:r[m+"_cost"] <
                                                       min(r[b+"_cost"] for b in pairs))
            robustness.append(row)
    risks = []
    for shared in (False,True):
        for rate in (0.,.001,.005,.01):
            for m in METHODS:
                ok,cost = pressure(rows,m,rate,shared=shared)
                risks.append(dict(shock="mission" if shared else "call",hazard=rate,method=m,
                                  completion=ok,cap_s=cost))
    return {"BOUNDS":bounds,"CLOCKS":robustness,"LOSSES":risks}


def public_tables(rows, dest=None, source=archive.BASE):
    tables = recalculate(rows)
    for stem, data in tables.items():
        records = [archive.rounded(r) for r in data]
        filename = "FLEXED_V8_OFFLINE_"+stem+".csv"
        if dest is None:
            with (source/filename).open(encoding="utf-8",newline="") as f:
                if list(csv.DictReader(f)) != [{k:str(v) for k,v in r.items()} for r in records]:
                    raise ValueError("Changed offline sensitivity "+stem)
        else:
            write(dest/filename, records, list(records[0]))
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export-costs", type=Path, required=True)
    extract(p.parse_args().export_costs)
