"""Forward-only calibration on a second set of sealed GPT delegations."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import gc
import json
from scripts import flexed_v8_whole_training as train
from scripts import flexed_v8_whole_contract as guard
from scripts import flexed_v8_chronology as chrono
from scripts.flexed_v8_compare_checks import issued
from scripts.flexed_v8_custody_prior import observations
from scripts.flexed_v8_slot_series import identity, run, digest, sealed

LOCK = "9ba4d6ef04aa2b6e89366f5e7fb3942433249ba62c1e6e16727f05ee5117af4a"
TARGET = train.HOME / "whole05.jsonl"
late = chrono.secondary
lab = train.lab
method = train.method
sensor = method.INSTRUMENT
SITES = lab.probe.source.PREFIX


@lru_cache(None)
def bank():
    keys, absent = late.supported()
    if set(keys) != {83, 86} or set(absent) != {85} or min(late.ASSIGN[k] for k in keys) <= 87:
        raise ValueError("Different recorded openings")
    signals, duties = {}, {}
    series = None
    for n in sorted(keys):
        control = late.programs(n)[0][1]["flexed"]
        current = control.history["first_streams"]["series"]
        chrono.before(87, current)
        if series is not None and current != series:
            raise ValueError("Unmatched calibration")
        series = current
        camera = control.settings["inspection"]
        exposure = observations(camera, 87)
        duties[n] = {k: "".join("1" if x else "0" for x in mask) for k, mask in exposure}
        if len(duties[n]) != len(exposure) or any(int(k) > 87 for k in duties[n]):
            raise ValueError("Late or repeated observed work")
    for b, items in lab.policy.calibration(series).blocks:
        for i, (stream, four) in enumerate(items):
            signals["%s.%d" % (b, i)] = b, tuple((u+r, u) for u, r in stream), (sum(four), four[0])
    if (len(signals), len({v[0] for v in signals.values()})) != (19, 15):
        raise ValueError("Unregistered clock sources")
    return signals, duties


@lru_cache(None)
def runtime():
    # Software identity is independent of the review archive, its seals,
    # timing scenarios and any other controller's behavior.
    files = sorted(Path("research/flexed_v8").glob("*.py"))
    files += [Path(x.__file__) for x in (guard, train, lab, lab.sim, late)] + [Path(__file__)]
    return sha256((LOCK+"".join(digest(f) for f in files)).encode()).hexdigest()


@lru_cache(None)
def signature():
    if digest(Path("docs/FLEXED_V8_NEXT_OPENING.md")) != LOCK:
        raise ValueError("Changed opening protocol")
    keys, missing = late.supported()
    body = (LOCK, train.signature(), runtime(),
            late.fingerprint(keys, missing), bank())
    return sha256(repr(body).encode()).hexdigest()


def tasks():
    clock, work = bank()
    for n, values in work.items():
        for mask in sorted(set(values.values())):
            for k, name in enumerate(clock):
                for i in range(2):
                    yield n, mask, "0100" if n in lab.sim.CAMPUS else "", name, method.ARMS[(k+i)%2]


def charge(n, name, group, history):
    if all(q.startswith("D") for q in group):
        return train.original_charge(n, "ordinary", group, history)
    _, stream, four = bank()[0][name]
    index = sum(site.startswith("S") for past in history for site in past)
    if len(group) not in (1, 4) or tuple(group) != SITES[index:index+len(group)]:
        raise ValueError("Unmatched service role")
    return (*(four if len(group) == 4 else stream[index]), 0)


def forced(arm, runtime):
    """Same proof and price checks for a fixed starting program."""
    if arm not in method.ARMS:
        raise ValueError("No intervention")
    def choose(p, f, s, c, o, scope, **kwargs):
        begin = perf_counter()
        q = guard._STANDARD(p, f, s, c, o, scope, intervention="survey", **kwargs)
        key = guard.certificate(p, f, s, c, o, scope, q, runtime=runtime, instrument=kwargs["instrument"])
        if key:
            q.update(price_key=guard.stamp(key), program=arm)
            if arm == "stream":
                q.update(selected="each", changed=False)
                q.pop("return_order", None)
        else:
            q.update(changed=False, selected=q["preferred"])
            q.pop("program", None)
            q.pop("return_order", None)
        elapsed = perf_counter() - begin
        if elapsed >= o["compute_ms"] * .001:
            q.update(why="calculation-limit", changed=False, selected=q["preferred"])
            q.pop("price_key", None)
            q.pop("program", None)
            q.pop("return_order", None)
        q["compute_s"] = perf_counter() - begin
        return q
    return choose


def execute(job, get_clock, decide):
    gc.collect(0)
    gc.collect(1)
    n, m, f, name, arm = job
    ticks, decisions = [], []
    def opening(*args, **kwargs):
        q = decide(*args, instrument=sensor, **kwargs)
        decisions.append(q)
        return q
    camera = lab.sensor(lab.sim.Camera, n, name, ticks, [])
    with patch.object(lab, "charge", get_clock), patch.object(lab.sim, "Camera", camera), \
            patch.object(chrono.paired_choice, "first_batch", opening):
        result = late.cell((n, m, f, "ordinary", "flexed"))
    if len(decisions) > 1 or result["actual_requests"] or result["opening_from"] != late.ASSIGN[n]:
        raise ValueError("Split execution")
    first = decisions[0] if decisions else {}
    if result["complete"]:
        # The common journal verifier compares JSON arrays. The live
        # simulator stores some candidate groups as Python tuples.
        issued(json.loads(json.dumps(result, allow_nan=False)))
        if (not first or result["observed"] != [list(g) for g, d, u, h in ticks]
                or abs(6 + sum(d for g, d, u, h in ticks) - result["overlap"] - result["wait"]
                       - result["cpu_hidden_ms"]/1000) > 2.e-5
                or (first["selected"] == "together") != (result["width"] == 4)
                or first["changed"] and (not first.get("price_key") or
                     not all(first[k]["ok"] for k in guard.GUARDS) or first["compute_s"] >= .040)):
            raise ValueError("Unbound continuation or clock")
    return dict(result, arm=arm, phase=name, clock_receipts=ticks, initial=first)


def simulate(job):
    return execute(job, charge, forced(job[-1], runtime()))


@lru_cache(None)
def calibrated():
    values, wall = sealed(TARGET, list(tasks()), signature())
    items = {(r["task"], r["mask"], r["phase"], r["arm"]): r for r in values}
    if len(items) != len(values):
        raise ValueError("Multiple assignments")
    clock, duties = bank()
    by = defaultdict(list)
    for name, (block, _, _) in clock.items():
        by[block].append(name)
    models, report = {}, []
    for n, work in duties.items():
        group = [r for r in values if r["task"] == n]
        keys = {(r["initial"]["signature"], r["initial"]["price_key"])
                for r in group if r["initial"].get("price_key")}
        if len(keys) != 1:
            raise ValueError("Inconsistent prior, starting price or plan")
        (tag, prices), = keys
        opt = late.programs(n)[0][1]["flexed"].settings["policy"]
        def cost(mask, b, a):
            return train.costs(items[n, mask, k, a] for k in by[b])
        pairs = [(source, b, cost(m, b, "stream"), cost(m, b, "survey"))
                 for source, m in work.items() for b in by]
        profile = method.fit(tag, pairs, minimum=opt["min_rows"], resamples=opt["resamples"])
        if profile is None or tag in models:
            raise ValueError("Insufficient or duplicate history")
        models[tag] = prices, profile
        decision = method.vote(profile, tag, opt, instrument=sensor)
        score = decision["scores"].get("survey", {})
        report.append(dict(task=n, opening=late.ASSIGN[n], cutoff=87, layouts=len(work),
                           different=len(set(work.values())), timing_sources=len(by), timings=len(clock),
                           rows=len(group), delivered=sum(r["complete"] for r in group),
                           off=sum(r["initial"].get("program") != r["arm"] for r in group),
                           selected=decision["selected"], bound=score.get("gain_s"),
                           risk=score.get("risk_delta"),
                           stream=method.average(a for i,j,a,b in pairs).lower,
                           survey=method.average(b for i,j,a,b in pairs).upper))
    return models, report, wall


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        _, rows, runtime = calibrated()
        print(*rows, sep="\n")
        chrono.save(args.report, "PRICES", rows)
        chrono.save(args.report, "CALIBRATION", runtime)
    else:
        run(TARGET, tasks, simulate, signature, args.workers)
