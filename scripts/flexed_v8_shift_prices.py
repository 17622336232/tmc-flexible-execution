"""Estimate complete orders from older observed clock pairs, with controlled drift."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from statistics import mean
from scripts import flexed_v8_whole_training as train
from scripts.flexed_v8_slot_series import digest, sealed, probe, run
from scripts.flexed_v8_compare_checks import issued

LOCK = "6a96695f89e29ab4e87fba3d5c81c1142f4bdd36ac2cccf449ec924f17e8ebb4"
TARGET = train.HOME / "whole07.jsonl"
REGIMES = ("base", "single-slow", "group-slow")
EXTRA = probe.EXTRA
method = train.method


def signature():
    if digest(Path("docs/FLEXED_V8_PRICE_SHIFT.md")) != LOCK or EXTRA != 4.75:
        raise ValueError("Changed service stress")
    return sha256((train.signature() + LOCK + digest(train.FIXED) + digest(Path(__file__))).encode()).hexdigest()


def delay(regime, group):
    if regime not in REGIMES or not group:
        raise ValueError("Unpriced workload")
    kind = {k[0] for k in group}
    if kind == {"D"}:
        return 0.
    if kind != {"S"} or len(group) not in (1, 4):
        raise ValueError("Unknown primary group")
    return EXTRA if regime == REGIMES[1 if len(group) == 1 else 2] else 0.


def shift(d, write, regime, group):
    extra = delay(regime, group)
    if not 0 < write <= d <= d+extra <= 48:
        raise ValueError("Unsupported or censored service")
    return d + extra, write, int(bool(extra))


def tasks():
    for n, m, f, key, arm in train.tasks():
        regime = REGIMES[1 + method.ARMS.index(arm)]
        yield n, m, f, regime + "/" + key, arm


def charge(task, name, group, past):
    stress, key = name.split("/")
    d, write, _ = train.training_charge(task, key, group, past)
    return shift(d, write, stress, group)


def simulate(job):
    return train.execute(job, charge, intervention=job[-1])


def old_runs():
    earlier = [r for r in train.recovered()[0] if r["complete"]]
    repaired, _ = sealed(train.FIXED, list(train.repair_jobs()), train.signature())
    return earlier + repaired


def quick(catalog, regime, overhead=.04, threshold=.25):
    """Movement-overlap proxy, not allowed to see the deployment clock."""
    gaps = defaultdict(list)
    for block, singles, bundle in catalog.values():
        if len(singles) != 4:
            raise ValueError("Missing clock")
        # First three uploads block. Their remaining time may overlap work.
        last = singles[-1][0] + delay(regime, ("S4",))
        four = bundle[0] + delay(regime, probe.source.PREFIX)
        gaps[block].append(sum(t for d, t in singles[:-1]) + last - four)
    if len(gaps) < 4:
        return "stream"
    return "survey" if mean(mean(v) for v in gaps.values()) - overhead > threshold else "stream"


@lru_cache(None)
def estimates():
    changed, times = sealed(TARGET, list(tasks()), signature())
    grid = {}
    for row in old_runs() + changed:
        if row["complete"]:
            issued(row)
        name = row["phase"]
        regime, clock = name.split("/") if "/" in name else ("base", name)
        key = row["task"], row["mask"], clock, row["arm"], regime
        if key in grid:
            raise ValueError("Duplicate price")
        grid[key] = row
    signals, duties = train.histories()
    blocks = defaultdict(list)
    for key, (source, _, _) in signals.items():
        blocks[source].append(key)
    if len(signals) != 14 or len(blocks) != 12:
        raise ValueError("Changed timing samples")
    fitted, report = {}, []
    base = train.trained()[0]
    for n, work in duties.items():
        opt = train.lab.sim.parameters(80)[n][1]["flexed"].settings["policy"]
        tag, = {r["initial"]["signature"] for r in grid.values()
                if r["task"] == n and r["initial"].get("signature")}
        for regime in REGIMES:
            def lookup(m, k, arm):
                bill = REGIMES[1 + method.ARMS.index(arm)]
                return grid[n,m,k,arm,regime if regime == bill else "base"]
            def cost(m, b, arm):
                return train.costs(lookup(m,k,arm) for k in blocks[b])
            pairs = [(p, b, cost(m, b, "stream"), cost(m, b, "survey"))
                    for p, m in work.items() for b in blocks]
            fitted[regime,tag] = fit = method.fit(tag,pairs,minimum=opt["min_rows"],resamples=opt["resamples"])
            if regime == "base" and fit != base[tag]:
                raise ValueError("Anchor mismatch")
            verdict = method.vote(fit,tag,opt,instrument=method.INSTRUMENT)
            score = verdict["scores"].get("survey",{})
            positions = [lookup(m,k,a) for m in set(work.values()) for k in signals for a in method.ARMS]
            report.append(dict(task=n, history=regime, layouts=len(work), clocks=len(blocks),
                           rows=len(positions), failed=sum(not q["complete"] for q in positions),
                           off=sum(q["arm"] != q["initial"].get("program") for q in positions),
                           choice=verdict["selected"], proxy=quick(signals,regime),
                           margin=score.get("gain_s"), risk=score.get("risk_delta"),
                           stream=method.average(a for i,j,a,b in pairs).lower,
                           survey=method.average(b for i,j,a,b in pairs).upper))
    return fitted, report, times


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report", type=Path)
    opt = parser.parse_args()
    if opt.report:
        _, records, timings = estimates()
        train.save(opt.report, "PRICES", records)
        train.save(opt.report, "CALIBRATION", timings)
        for r in records:
            print(r["task"],r["history"],r["choice"],r["proxy"],r["margin"],r["off"])
    else:
        run(TARGET, tasks, simulate, signature, opt.workers)
