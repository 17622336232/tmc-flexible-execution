"""When would one co-read shorten *this* full delivery?

Compare only sealed, independently passed jobs. Copy no judgments. The
question of interest is how much service delay a paired read can afford
once the body has actually waited to obtain its extra image. Do not
assign a fraction of one real compound reply to either old question.
"""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_clocks import model,transfer,BASE,overlap_at


def fields(labels):
    all_fields=[k for token in labels for k in token.split("+")]
    if len(set(all_fields))!=len(all_fields) or "entry" not in all_fields:
        raise ValueError("Repeated or missing first judgment")
    return set(all_fields)


def joint_name(arm):
    bundles=[k for k in arm["durations"] if "+" in k
             and all(item.startswith("S") for item in k.split("+"))]
    if len(bundles)!=1:
        return None
    pair=bundles[0].split("+")
    if (len(pair)!=2 or not all(k.startswith("S") and k[1:].isdigit() for k in pair)
            or abs(int(pair[0][1:])-int(pair[1][1:]))!=1):
        return None
    return bundles[0]


def schedule(merged,reference,donor,measured,timeout):
    """Use a whole earlier role clock at each shared position."""
    pair=joint_name(merged)
    if (not pair or any("+" in k or not isfinite(v) or v<=0 for k,v in donor.items())
            or set(donor)!=set(reference["durations"])
            or set(donor)!=fields(merged["durations"])):
        raise ValueError("Need one adjacent survey pair and a complete single-read clock")
    if not measured or any(not isfinite(x) or not 0<x<=timeout for x in measured):
        raise ValueError("Missing or invalid observed pair cost")
    ordinary=transfer(reference,donor)
    # A second, opportunistic D + S reading is retained at its own actual
    # time. It is not independent calibration for a new S + S question.
    incidental={k:v for k,v in merged["durations"].items() if "+" in k and k!=pair}
    setup=reference.get("setup",0.)-merged.get("setup",0.)
    def change(t):
        clocks={k:(t if k==pair else incidental[k] if k in incidental else donor[k])
                for k in merged["durations"]}
        with_pair=transfer(merged,clocks)
        if ordinary["capped"] or with_pair["capped"]:
            raise ValueError("Only uncapped successful timelines are comparable")
        return ordinary["seconds"]-with_pair["seconds"]-setup
    lo=1e-7
    hi=timeout
    if change(lo)<=0:
        threshold=0.
    elif change(hi)>0:
        threshold=hi
    else:
        for _ in range(48):
            mid=(lo+hi)/2
            if change(mid)>0:
                lo=mid
            else:
                hi=mid
        threshold=hi
    return dict(ordinary_s=ordinary["seconds"],pair_threshold_s=threshold,
        incidental_s=incidental,setup_difference=setup,
        observed_pair_s=merged["durations"][pair],
        same_singles_observed_pair_delta_s=change(merged["durations"][pair]),
        fixed_photo_deltas_s=[change(t) for t in measured],
        # Additional *terminal* failure probability that cancels a positive
        # seconds gain at the previously registered restricted-time cap.
        break_even_extra_failure=[max(0.,gain)/(merged["limit"]-ordinary["seconds"]+reference.get("setup",0.)+gain)
            if gain>0 else 0. for gain in (change(t) for t in measured)])


def held_flight(ordinary,first,second,pair_clock,donor,fee):
    """Keep both physical legs. The first of them cannot overlap an unsent job."""
    names={name:i for i,name in ordinary["roles"].items() if name}
    locations=[names[first],names[second]]
    if (locations[0]+1!=locations[1] or not 0<pair_clock or fee<0 or
            any(not k.startswith("S") for k in (first,second))):
        raise ValueError("Not adjacent forward jobs")
    jobs=[next(job for job in ordinary["services"] if job[-1]==idx) for idx in locations]
    def blocked(job,seconds):
        return seconds-overlap_at([job],ordinary["action"],ordinary["name"],seconds)
    singles=blocked(jobs[0],donor[first])+blocked(jobs[1],donor[second])
    co_read=blocked(jobs[1],pair_clock)
    return dict(two_blocks_s=singles,one_block_s=co_read,fee_s=fee,
                saved_s=singles-co_read-fee)


def same_route(folder,merged,ordinary,donors,prior):
    """Require the original two advances, permissions and a verified prefix."""
    from dataclasses import replace
    from scripts.flexed_v8_mobile_profile import replay
    from research.flexed_v8.pair_schedule import capacity
    ep=folder/ordinary["name"]
    events=lines(folder/merged["name"]/"private/robot/scheduler.jsonl")
    issues=[r for r in events if r["event"]=="paired-input"]
    if len(issues)!=1:
        return dict(available=False,why="no unique prompted pair")
    issue=issues[0]
    a,b=[x["station"] for x in issue["fields"]]
    role=joint_name(merged)
    if merged["roles"][issue["step"]]!=role or set(role.split("+"))!={a,b}:
        return dict(available=False,why="no verified common pair")
    names={name:i for i,name in ordinary["roles"].items() if name}
    i=names[a]
    logged=lines(ep/"private/robot/scheduler.jsonl")
    by_step={r["step"]:r["site"] for r in logged if r["event"]=="advance"}
    if names[b]!=i+1 or by_step.get(i-1)!=a or by_step.get(i)!=b or not by_step.get(i+1,"").startswith("S"):
        return dict(available=False,why="no consecutive observed advances")
    c=by_step[i+1]
    photos={(r["step"],r["key"]) for r in read(ep/"grade.json")["adopted"]}
    if not {(i-1,a),(i,b),(i+1,c)}.issubset(photos):
        return dict(available=False,why="not all actual sources were adopted")
    opt,s,_,_=replay(ep,i)
    before=replace(s,age=0.,sends=s.sends+1)
    proof=capacity(before,opt)
    # Check the raw budget separately. Initial preparation is an observed
    # past serial cost. The zero-setup experiment is explicitly synthetic.
    equal=replace(before,remaining=before.remaining+ordinary["setup"])
    check=capacity(equal,opt)
    if not check["ok"] or before.work()[:3]!=[a,b,c]:
        return dict(available=False,why="no covered co-read at common zero setup",
                    raw=proof,zero_setup=check,remaining_s=before.remaining)
    fee=opt["compute_ms"]/1000.
    observed=merged["durations"][role]
    values={}
    for name,example in donors.items():
        run=lambda length:held_flight(ordinary,a,b,length,example["durations"],fee)
        values[name]=dict(measured=run(observed),
                          earlier_pair_scenarios=[run(v)["saved_s"] for v in prior])
    return dict(available=True,raw_eligible=proof["ok"],raw=proof,zero_setup=check,remaining_s=before.remaining,
        remaining_without_setup_s=equal.remaining,pair=role,third=c,observed_pair_s=observed,by_clock=values,
        assumption="Only for common zero setup. Keep the real single-read flight, all conditional follow-ups and every later event cost. A changed future answer is never scored.")


def placement(comparisons):
    """Compare two distinct pair placements on a common, approved trajectory."""
    candidates={q["pair_method"]:q["same_route"] for q in comparisons if q["reference"]=="without-merge"
                and q["same_route"] and q["same_route"]["available"]}
    if not {"flexed","without-history"}<=set(candidates):
        return dict(available=False)
    new,fixed=candidates["flexed"],candidates["without-history"]
    if new["pair"]==fixed["pair"]:
        return dict(available=False,reason="same placement")
    if set(new["by_clock"])!=set(fixed["by_clock"]):
        raise ValueError("Unmatched reference intervals")
    rows=[]
    for name,c in new["by_clock"].items():
        ref=fixed["by_clock"][name]
        if len(c["earlier_pair_scenarios"])!=len(ref["earlier_pair_scenarios"]):
            raise ValueError("Incompatible calibration")
        delta=[a-b for a,b in zip(c["earlier_pair_scenarios"],ref["earlier_pair_scenarios"])]
        rows.append(dict(donor=name,same_pair_time_s=delta,
                         observed_pair_time_s=c["measured"]["saved_s"]-ref["measured"]["saved_s"]))
    values=[s for q in rows for s in q["same_pair_time_s"]]
    actual=[q["observed_pair_time_s"] for q in rows]
    def summary(v):
        return dict(mean=sum(v)/len(v),minimum=min(v),maximum=max(v),
                    signs=[sum(x>.001 for x in v),sum(abs(x)<=.001 for x in v),sum(x<-.001 for x in v)])
    independent_clocks=[]
    for row in rows:
        vector=row["same_pair_time_s"]
        if not vector or not all(isfinite(v) for v in vector):
            raise ValueError("No valid matched latency settings")
        independent_clocks.append(dict(donor=row["donor"],mean=sum(vector)/len(vector),
                                       cancels=max(vector)-min(vector)<1e-7))
    matched={v["donor"] for v in independent_clocks if v["donor"] not in {"typefly","srdrone","original"}}
    def by_donor(names):
        index=[i for i,r in enumerate(rows) if r["donor"] in names]
        if not index:
            return None
        return dict(n=len(index),names=[rows[i]["donor"] for i in index],
                    equal_s=summary([independent_clocks[i]["mean"] for i in index]),
                    individual_s=summary([actual[i] for i in index]))
    return dict(available=True,selected=new["pair"],fixed=fixed["pair"],
                clocks=independent_clocks,all_donors=by_donor(new["by_clock"]),same_reader=by_donor(matched),
                both_admitted_without_clock_change=new["raw_eligible"] and fixed["raw_eligible"],
                rows=rows,equal_s=summary(values),individual_s=summary(actual),
                scope="One physical reference, conditional on the rest of the inspection being unchanged. Positive favors FlexED.")


def results(folder,*,require_complete=True):
    cfg=read(folder/"registration.json")["config"]
    path=Path(cfg["history"])
    if digest(path)!=read(folder/"registration.json")["files"][str(path)]:
        raise ValueError("Prior mismatch")
    rows=read(path)["adjacent_surveys"]
    if not rows or not all(q["ok"] for q in rows):
        raise ValueError("All calibration failures must be treated separately")
    fixed=[q["duration"] for q in rows]
    arms={}
    excluded={}
    for k in cfg["order"]:
        if not (folder/k/"digests.json").is_file():
            if require_complete:
                raise ValueError("A registered trial is unsettled")
            excluded[k]="not available"
            continue
        info=model(folder/k,cfg)
        if "reason" in info:
            excluded[k]=dict(failure=info["reason"],charged=info["charged_s"])
        else:
            calls=lines(folder/k/"private/robot/model_calls.jsonl")
            # Only the pre-entry setup is moved to a common zero. It is
            # before dispatch or body overlap and entirely serial here.
            setup=sum(calls[0].get("preparation_seconds",{}).values())
            if setup<0 or setup>info["gross"]:
                raise ValueError("Invalid preparation interval")
            arms[k]=dict(info,setup=setup)
    complete={k:a for k,a in arms.items() if not any("+" in v for v in a["durations"])}
    comparisons=[]
    for k,arm in arms.items():
        if not joint_name(arm):
            if k not in complete:
                excluded[k]="No supported one-pair co-read"
            continue
        for name,ref in complete.items():
            grid={source:schedule(arm,ref,example["durations"],fixed,cfg["per_request"])
                  for source,example in complete.items()}
            def bounds(values):
                return [min(values),max(values)]
            local=same_route(folder,arm,ref,complete,fixed) if name in ("without-merge","flexed") else None
            comparisons.append(dict(pair_method=k,fields=joint_name(arm),reference=name,clocks=grid,same_route=local,
               threshold_s=bounds([q["pair_threshold_s"] for q in grid.values()]),
               scenarios=len(fixed)*len(grid),
               historical_delta_s=bounds([v for q in grid.values() for v in q["fixed_photo_deltas_s"]]),
               extra_failure_limit=bounds([v for q in grid.values() for v in q["break_even_extra_failure"]]),
               same_singles_delta_s=bounds([q["same_singles_observed_pair_delta_s"] for q in grid.values()])))
    return dict(group=folder.name,registration=digest(folder/"registration.json"),excluded=excluded,
                photo_pair_times=fixed,individual_donors=sorted(complete),comparisons=comparisons,
                placement=placement(comparisons))


def main():
    ap=ArgumentParser()
    ap.add_argument("groups",nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    rows=[results(BASE/group) for group in args.groups]
    write(args.out,dict(program=digest(Path(__file__)),rows=rows,
        scope="Conditional on success and fixed actions, with initial setup removed from both. All other incidental co-reads keep their measured time. Positive deltas favor the trace with co-reads. Differences combine changes in travel, grouping and adoption. No new trial or success. The grid is not an independent sample."))
    for group in rows:
        if group["placement"]["available"]:
            print("Placement by whole sequence",group["placement"]["all_donors"],"comparable readers",group["placement"]["same_reader"])
        for r in group["comparisons"]:
            print(group["group"],r["pair_method"],r["fields"],r["reference"],r["scenarios"],
                  *([round(x,3) for x in r[key]] for key in ("threshold_s","same_singles_delta_s","historical_delta_s","extra_failure_limit")))


if __name__=="__main__":
    main()
