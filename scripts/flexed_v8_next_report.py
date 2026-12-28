"""Verify the forward matched-pair experiment and its coverage."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from scripts import flexed_v8_next_trial as trial
from scripts.flexed_v8_next_trial import nx
from scripts.flexed_v8_slot_series import identity, sealed, digest
from scripts.flexed_v8_integrated_report import compare
from scripts.flexed_v8_compare_checks import issued

METHODS = trial.MODES + ("prior", "independent", "srdrone", "typefly")


def verify():
    results, runtime = sealed(trial.TARGET, list(trial.tasks()), trial.signature())
    sources = nx.chrono.first.HOME / "chronology01.jsonl"
    records = nx.chrono.first.lines(sources)
    meta, = nx.chrono.first.lines(Path(str(sources) + ".times"))
    if (meta["sha"] != digest(sources) or meta["build"] != nx.chrono.build() or
            meta["requests"] or any(r["actual_requests"] for r in records)):
        raise ValueError("Changed pre-existing controller")
    peers = [r for r in nx.chrono.context(87)[1] if r["arm"] in METHODS]
    independent = [dict(r, arm="independent") for r in records
                   if r["cutoff"] == 87 and r["variant"] == "independent"]
    offers, substitution = trial.matched()
    audit = defaultdict(list)
    openings = defaultdict(set)
    for r in results:
        if not r["complete"]:
            continue
        first = r["initial"]
        if first.get("price_key"):
            offer = offers[first["signature"]]
            if first["price_key"] != nx.guard.stamp(offer.start):
                raise ValueError("Foreign opening price")
        if first.get("changed"):
            if not all(first[k]["ok"] for k in nx.guard.GUARDS) or first["compute_s"] >= .040:
                raise ValueError("Unverified intervention")
            if r["arm"] == "flexed":
                score = first["scores"]["survey"]
                if (not first["history_matched"] or score["risk_delta"] > 0
                        or score["gain_s"] <= .25 or not score["accepted"]):
                    raise ValueError("Invalid price")
        for i, (group, total, write, count) in enumerate(r["clock_receipts"]):
            if (group != r["observed"][i] or (total,write,count) !=
                    nx.train.original_charge(r["task"], r["phase"], group, r["observed"][:i])):
                raise ValueError("Changed service")
        if first["why"] != "calculation-limit":
            openings[r["task"],r["arm"]].add((tuple(r["observed"][0]),
                                      tuple(first.get("return_order", ())), first.get("price_key")))
        # Pending callbacks occur only while the sensor is actually busy.
        # The opening must be constant across ALL phases. Full traces up to
        # a receipt must also be constant at equal observed timings.
        audit[r["task"], r["arm"], r["phase"]].append((issued(r), r["clipped"], first))
    if len(openings) != 6 or any(len(v) != 1 for v in openings.values()):
        raise ValueError("Changed opening before observation")
    coverage = []
    for (n, arm, phase), rows in sorted(audit.items()):
        stable = len({k for k, c, q in rows if not c})
        if stable != 1:
            raise ValueError("Changed unobserved opening")
        coverage.append(dict(task=n, arm=arm, phase=phase, eligible=len(rows),
                             opening_count=len(openings[n,arm]), distinct=stable,
                             grouped=sum(q["selected"]=="together" for k,c,q in rows),
                             priced=sum(q.get("history_matched",False) for k,c,q in rows),
                             limited=sum(q["why"]=="calculation-limit" for k,c,q in rows),
                             max_open_ms=max(1000*q["compute_s"] for k,c,q in rows)))
    data = results + peers + independent
    expected = [v[:-1]+(a,) for v in nx.chrono.context(87)[2] for a in METHODS]
    if Counter(map(identity,data)) != Counter(expected):
        raise ValueError("Missing or duplicate comparison")
    summary = [row for row in compare(data, modes=METHODS, reverse=()) if
               row["weight"] == "design" and (row["clock"] == "all" or not row["task"])]
    return dict(MATCH=substitution, OPERATOR=coverage, RESULTS=summary, WALL=runtime)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tables = verify()
    for label, values in tables.items():
        nx.chrono.save(args.output, label, values)
    for row in tables["RESULTS"]:
        if row["task"] == 0 and row["clock"] == "all":
            print(row["arm"], row["delivered"], round(row["total_s"], 3), round(row["wait"], 3))
