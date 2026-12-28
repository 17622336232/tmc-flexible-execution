"""Score complete precompiled runs, including losses due to unmatched openings."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from scripts import flexed_v8_catalog_trial as trial
from scripts import flexed_v8_shift_report as earlier
from scripts.flexed_v8_catalog_trial import identity,sealed,train,context
from scripts.flexed_v8_compare_checks import issued
from scripts.flexed_v8_integrated_report import compare

LATE = ("flexed","prior","srdrone","typefly")


def audit(rows, sheets):
    counts = defaultdict(Counter)
    first = defaultdict(set)
    for r in rows:
        mode,n = r["arm"],r["task"]
        latest = mode == trial.NORMAL
        if latest:
            sheet = sheets[87]["base"]
            timer = train.original_charge
        else:
            sheet = sheets[80][mode]
            timer = trial.environment.charge
        index = (87 if latest else 80,n,mode)
        counter = counts[index]
        counter["rows"] += 1
        if r["actual_requests"] or r["input_history"] != sheet.observed:
            raise ValueError("Not a fixed historical source")
        if not r["complete"]:
            counter["fail"] += 1
            continue
        issued(r)
        for i,(g,d,w,h) in enumerate(r["clock_receipts"]):
            if g != r["observed"][i] or timer(n,r["phase"],g,r["observed"][:i]) != (d,w,h):
                raise ValueError("Different service")
        q = r["initial"]
        counter["grouped"] += r["width"]==4
        counter["matched"] += bool(q.get("historical"))
        counter["missing"] += q["why"]=="no-previous-template"
        counter["preserved"] += n==84 and r["width"]==1
        counter["limit"] += q["why"]=="calculation-limit"
        counter["opening_ms"] += 1000*q["compute_s"]
        if q.get("historical"):
            v, = [x for x in sheet.items if x.profile.contract==q["signature"]]
            if (q["training_source"] != sheet.observed or
                    q.get("price_key",v.start)!=v.start):
                raise ValueError("Unregistered programme or treatment")
        if q["changed"]:
            score = q["scores"]["survey"]
            if (not q["historical"] or not score["accepted"] or score["gain_s"]<=.25
                   or score["risk_delta"]>0 or q["compute_s"]>=.040
                   or not all(q[g]["ok"] for g in trial.prepared.guard.GUARDS)):
                raise ValueError("Unverified departure")
        elif "return_order" in q or q["selected"]!=q["preferred"]:
            raise ValueError("Partial unapproved intervention")
        if q["why"]!="calculation-limit":
            first[index].add((tuple(r["observed"][0]),tuple(q.get("return_order",())),
                             q.get("price_key"),q.get("training_source")))
    if (len(counts)!=23 or set(first)!=set(counts) or any(len(v)!=1 for v in first.values())):
        raise ValueError("A future condition affected initial actions")
    out = []
    for (cut,n,h),c in sorted(counts.items()):
        fields = ("rows","fail","matched","missing","preserved","limit","grouped")
        out.append(dict(cut=cut,task=n,history=h,**{k:c[k] for k in fields},distinct=1,
                        opening_ms=c["opening_ms"]/(c["rows"]-c["fail"])))
    return out


def cohorts(rows,reference):
    # Three interleaved historical choices, with actual charges as specified.
    early = [r for r in rows if r["arm"]!=trial.NORMAL]
    seen = defaultdict(dict)
    for r in early:
        k = identity(r)[:-1]
        regime = k[3].split("/")[0]
        mode = r["arm"]
        if k not in reference or mode in seen[k] or regime not in trial.FUTURE[mode]:
            raise ValueError("Mismatched price history")
        seen[k][mode] = r
    if set(seen)!=set(reference):
        raise ValueError("Unrealized deployment")
    for title in ("fixed","persistent","reversed"):
        data = {}
        for key, samples in seen.items():
            regime = key[3].split("/")[0]
            mode = "base" if title=="fixed" else earlier.FLIP[regime] if title=="reversed" else regime
            prior = reference[key]
            cell = dict(prior)
            cell["flexed"] = samples[mode]
            data[key] = cell
        for r in earlier.aggregate(data):
            if r["arm"] not in earlier.MAPPED and (not r["task"] or r["history"]=="mix"
                                                   or r["history"]=="base" and title=="fixed"):
                yield dict(comparison=title,**r)


def late_group(values):
    data = [dict(r,arm="flexed") for r in values if r["arm"]==trial.NORMAL]
    peers = [r for r in context(87)[1] if r["arm"] in LATE]
    if Counter(map(identity,data)) != Counter(context(87)[2]):
        raise ValueError("Missing later positions")
    return [r for r in compare(data+peers,modes=LATE,reverse=())
            if r["weight"]=="design" and (r["clock"]=="all" or not r["task"])]


@lru_cache(None)
def verify():
    rows,time = sealed(trial.TARGET,list(trial.tasks()),trial.signature())
    return rows,audit(rows,trial.register()),time


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("output",type=Path)
    prefix = p.parse_args().output
    values,coverage,wall = verify()
    peer_data = earlier.inspect()[0]
    results = list(cohorts(values,peer_data))
    later = late_group(values)
    for v in results:
        if v["scope"]=="all" and not v["task"] and (v["arm"]=="flexed" or v["history"]=="mix"):
            print(v["comparison"],v["history"],v["arm"],v["delivered"],round(v["total_s"],3))
    for v in later:
        if v["task"]==0 and v["clock"]=="all":
            print("late",v["arm"],v["delivered"],round(v["total_s"],3))
    for name,values in (("COVERAGE",coverage),("EARLY",results),("NEXT",later),("WALL",wall)):
        train.save(prefix,name,values)
