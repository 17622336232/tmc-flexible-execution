"""Prices for a *controller decision*, distinct from answering a picture.

Use earlier, uninterrupted four-site service sequences as whole blocks.
Only a timestamp-free cost table is passed to the execution loop. There
is no scene identity, sensor content, current response or score key here.
"""
from math import isfinite
from time import perf_counter


def cost(vector,legs):
    if len(vector)!=4 or len(legs)!=3 or any(
            type(v) not in (int,float) or not isfinite(v) or v<=0 for v in (*vector,*legs)):
        raise ValueError("Incomplete measured clocks")
    return sum(max(t,l) for t,l in zip(vector,legs))+vector[-1]


def support(evidence,minimum,limit):
    if not isinstance(evidence,dict) or set(evidence)!={"blocks","paired"}:
        return False
    blocks,pairs=evidence["blocks"],evidence["paired"]
    def legal_time(t):
        return type(t) in (int,float) and isfinite(t) and 0<t<=limit
    if (not isinstance(blocks,list) or len(blocks)<minimum or not isinstance(pairs,list) or not pairs
            or any(type(r) is not dict or set(r)!={"block","series","startup_failed","after_entry_failed"}
                   or type(r["block"]) is not int or type(r["startup_failed"]) is not int
                   or not isinstance(r["series"],list) or not r["series"]
                   or r["startup_failed"]<0 or r["after_entry_failed"] is not False
                   or len(r["series"])+r["startup_failed"]!=2
                   or any(not isinstance(row,list) or len(row)!=4
                          or any(not legal_time(t) for t in row) for row in r["series"])
                   for r in blocks)):
        return False
    keys={r["block"] for r in blocks}
    if (len(keys)!=len(blocks) or any(type(r) is not dict or set(r)!={"block","valid","seconds"}
            or type(r["block"]) is not int or r["block"] not in keys
            or r["valid"] is not True or not legal_time(r["seconds"]) for r in pairs)
            or len({r["block"] for r in pairs})!=len(pairs)):
        return False
    # Two controller-context measurements only stress the already required
    # four picture-only group readings. They cannot establish reliability.
    return len(pairs)>=2


def envelope(blocks,legs):
    """An optimistic price for singles over every intact historical trace."""
    return min(cost(row,legs) for b in blocks for row in b["series"])


def camera_samples(prior,options):
    """Separate searches from mandatory per-site attribute reports.

    A non-match in a search often asks only for an identity. Such times
    cannot stand in for reading and filtering a property at every site.
    Use the pre-existing independent four-layout survey calibration. No
    eligibility, labels, camera order or result of the current task here.
    """
    if not options.get("match_field_demand") or options.get("single_target"):
        return prior.get("commissioned",())
    rows=prior.get("whole_surveys",())
    if (not isinstance(rows,(tuple,list)) or len(rows)!=4
            or any(not isinstance(r,dict) or r.get("kind")!="multi-field"
                   or r.get("valid") is not True or r.get("usable") is not True
                   or type(r.get("group")) is not str or not r["group"] or "/" in r["group"]
                   or type(r.get("single")) not in (int,float)
                   or not 0<r["single"]<=options["service_bound"] for r in rows)
            or len({r["group"] for r in rows})!=len(rows)):
        return ()
    return [dict(role="S",n=1,status="complete",block=r["group"],duration=r["single"]) for r in rows]


def adjust(priced,s,prices,options):
    """Only change the clock estimate *after* all ordinary feasibility checks.

    Without the measured controller evidence, keep the original order.
    No new permission, observation, repair, or terminal shortcut is created.
    """
    start=perf_counter()
    if ("gain_s" not in priced or priced.get("finish_after_all") is not True
            or not priced.get("proof",{}).get("ok") or s.collective_tails!=((),)
            or not options.get("single_pass_camera") or not s.verified_finish
            or len(s.order)!=4 or s.at!=s.order[0] or s.facts):
        return priced
    out=dict(priced,selected="single",why="no-matched-control-history")
    blocks=prices.prior.get("decision_clocks")
    minimum=max(4,options["min_rows"])
    if support(blocks,minimum,options["service_bound"]):
        from statistics import median
        shutter=median(prices.shots)
        legs=[prices.front_duration(a,b,minimum)+shutter for a,b in zip(s.order,s.order[1:])]
        if abs(sum(legs)+3*shutter-priced["motion_and_spares_s"])>1.e-6:
            raise ValueError("Cannot change the physical projection during a decision")
        single=envelope(blocks["blocks"],legs)
        reads=()
        if options.get("commissioned"):
            # A conditional plan can delegate single-image reads. Compare a
            # deferred group also against the cheaper, authorized single reads.
            from itertools import permutations
            rows=camera_samples(prices.prior,options)
            if (len(rows)!=4 or len(rows)<minimum
                    or any(v.get("n")!=1 or v.get("role")!="S" or v.get("status")!="complete"
                           or type(v.get("duration")) not in (int,float)
                           or not 0<v["duration"]<=options["service_bound"] for v in rows)
                    or len({v.get("block") for v in rows if v.get("block")})!=len(rows)):
                out.update(why="missing-role-support",compute_s=priced["compute_s"]+perf_counter()-start)
                return out
            reads=tuple(v["duration"] for v in rows)
            assignments=[cost(p,legs) for p in permutations(reads)]
            price=min(assignments)
            scope=("all attributes" if options.get("match_field_demand") and not options.get("single_target")
                   else "named search")
            out.update(ordinary_single_s=single,delegated_single_s=price,
                       delegated_max_s=max(assignments),camera_history=scope)
            single=min(single,price)
        group=max([priced["measured_upper_s"]]+[r["seconds"] for r in blocks["paired"]])
        gross=single-priced["motion_and_spares_s"]-options["compute_ms"]/1000.
        saving=gross-group
        yes=saving>options["margin"]
        if options.get("single_target"):
            home=[prices.travel(k,"H") for k in s.order]
            if any(not 0<t<=options["home_bound"] for t in home):
                out.update(why="missing-stop-cost",compute_s=priced["compute_s"]+perf_counter()-start)
                return out
            # A group reaches the final camera even if an earlier one
            # carried the target. A one-at-a-time search may go straight home.
            unknown=bool(options.get("unknown_position"))
            stop=min(stopping_costs(s.order,blocks["blocks"],legs,home,unknown=unknown))
            if reads:
                # The first picture might already answer the question.
                stop=min(stop,min(reads)+home[0])
            out.update(all_sites_price=dict(selected="combine" if yes else "single",gain_s=saving),
                       return_s=home,earliest_stop_reference_s=stop,
                       remaining_positions=len(home),uncertain_order=("all possible stops" if unknown else "uniform public permutation"))
            single=stop-home[-1]
            gross=single-priced["motion_and_spares_s"]-options["compute_ms"]/1000.
            saving=gross-group
            yes=saving>options["margin"]
        out.update(selected="combine" if yes else "single",
                   why="supported-decision-clocks" if yes else "keep-overlapped-decisions",
                   single_reference_s=single,measured_upper_s=group,gain_s=saving,
                   latest_profitable_group_s=gross-options["margin"],
                   before_role_adjustment=dict(selected=priced["selected"],gain_s=priced["gain_s"],
                              single_s=priced["single_reference_s"],group_s=priced["measured_upper_s"]),
                   prior_layouts=len(blocks["blocks"]),decision_group_stress=len(blocks["paired"]),
                   startup_failures=sum(b["startup_failed"] for b in blocks["blocks"]),
                   decision_traces=sum(len(b["series"]) for b in blocks["blocks"]),
                   risk_note="Prior measured range, post-entry only. Rare losses and new task mix remain uncertain.")
    out["compute_s"]+=perf_counter()-start
    if out["compute_s"]>options["compute_ms"]/1000:
        out.update(selected="single",why="calculation-limit")
    return out

def stopping_costs(order,blocks,legs,home,*,unknown=False):
    """Expected time until an observed stop, subject to one random permutation.

    Price each fixed prefix policy on every position. Give individual
    decisions ideal overlaps, even on a hit. The same natural endpoint
    follows the actual judgment. No knowledge of the realized permutation.
    """
    if (len(order)!=4 or len(set(order))!=4 or len(home)!=4
            or any(not isfinite(v) or v<=0 for v in home)):
        raise ValueError("Missing return from a possible stopping point")
    for block in blocks:
        for row in block["series"]:
            cost(row,legs)
            prices=[sum(max(row[j],legs[j]) for j in range(n))+row[n]+home[n] for n in range(4)]
            yield min(prices) if unknown else sum(prices)/4
