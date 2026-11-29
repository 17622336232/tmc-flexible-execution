"""Check the value of deferring an independent read until another read is released.

Observed individual-request and motion timestamps specify scale only. B's possible
answers and unmeasured joint service durations are explicitly hypothetical.
"""
import argparse
from functools import lru_cache
from itertools import product
from math import isclose
from pathlib import Path

from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.cross_source_workflow import CrossSourceWorkflow
from research.flexible_scheduling.event_workflow import Mission, Query
from research.flexible_scheduling.native_joint_execution import NativePlanner
from research.flexible_scheduling.paired_policy_value import Outcome, choose
from scripts.flexed_v6_terminal_audit import ROOT as ARCHIVE
from scripts.continuing_native_joint_execution import signature


OUTPUT = Path("outputs/flexed-v6/mechanism/conditional-serial-dev01.json")
ASSAY = Path("outputs/continuing/flexed-conditional-pair-dev02")
TICKS = 1000


def observed_scale():
    root = ARCHIVE/"house-56-conditional-inspection-return"/"joint-retain-report-turn"
    receipt = root.with_suffix(".receipt.json")
    if read(receipt)["files"] != signature(root):
        raise ValueError("The source timing receipt does not match the sealed run")
    robot = root/"private/robot"
    calls = read_trace_rows(robot/"model_calls.jsonl")[0]
    expected = ("椅子", "窗户", "绿植")
    ordered = tuple(call["input"]["this_request_scope"]["open_for_reading"][0]["field"] for call in calls)
    if ordered != expected:
        raise ValueError("The archived timing source does not match the three-read structure")
    started = [call["dispatched_monotonic_seconds"] for call in calls]
    ended = [call["return_monotonic_seconds"] for call in calls]
    events = read_trace_rows(robot/"timeline.jsonl")[0]
    shutter = next(e["monotonic_seconds"] for e in events if e["event"] == "joint_pending_capture")
    going_back = next(e["monotonic_seconds"] for e in events if e["event"] == "action_started" and e["step"] == 2)
    back = next(e["monotonic_seconds"] for e in events if e["event"] == "action_finished" and e["step"] == 2)
    return dict(single_s=[end-start for start,end in zip(started, ended)], acquire_s=shutter-started[0],
                return_s=back-going_back, receipt_sha256=digest(receipt))


def closed_form(single, move, back, ab, ac, positive, *, permitted):
    a, b, c = single
    ordinary = a + move + max(b, back) + positive*c
    if not permitted:
        return {"wait_then_read": ordinary}
    return {
        "ask_front_during_capture": max(a, move) + max(b, back) + positive*c,
        "gather_then_AB": move + max(ab, back) + positive*c,
        "gather_then_B": move + max(b, back) + (ac if positive else a),
    }


def compare(single, move, back, ab, ac, probability, permitted):
    a, b, c = single
    mission = Mission(("front", "side"),
        (Query("A", (0,)), Query("B", (1,), prior=probability), Query("C", (1,), (((1, True),),))),
        ((0, move-1), (back, 0)), (1, 1), (True, permitted), 0, 1, (0, a, max(a,b,c)*2), finish=0)
    graph = CrossSourceWorkflow(mission, ab,
        read_prices={(0,1): a, (1,2): b, (1,4): c, (2,3): ab, (2,5): ac})
    planner = NativePlanner(graph, quotient=False, calibrated_return=True)

    @lru_cache(None)
    def oracle(state):
        if graph.complete(state):
            return 0
        candidates = []
        for dispatch in planner.options(state):
            if any(mask & 6 == 6 for _, mask in dispatch.reads):
                raise AssertionError("A batch was allowed to read the condition it would open")
            elapsed, branches = graph.successors(state, dispatch)
            candidates.append(elapsed + sum(prob * oracle(child) for prob,child in branches))
        return min(candidates)

    root = graph.initial()
    result = oracle(root)
    competitors = [NativePlanner(graph, quotient=q, calibrated_return=True).solve(root)
                   for q in (False, True)]
    if not all(r["proved"] and isclose(r["value_ticks"],result) for r in competitors):
        raise AssertionError("The bounded search and complete enumeration disagree")

    neg = closed_form(single,move,back,ab,ac,False,permitted=permitted)
    pos = closed_form(single,move,back,ab,ac,True,permitted=permitted)
    fixed = {k: (1-probability)*v+probability*pos[k] for k,v in neg.items()}
    if result > min(fixed.values()) + 1e-7:
        raise AssertionError("The exact scheduler missed an admitted complete strategy")
    if not permitted and (competitors[0]["action"].motion or competitors[0]["action"].reads != ((0,1),)):
        raise AssertionError("The shared candidate filter dropped the legal first read")
    return dict(compound_s=dict(AB=ab/TICKS, AC=ac/TICKS), p_B=probability, early_capture=permitted,
                optimal_s=result/TICKS, fixed_s={k:v/TICKS for k,v in fixed.items()},
                exact_raw_states=oracle.cache_info().currsize,
                exact_options_expanded=[r["expanded"] for r in competitors])


def evaluate_fixed_pair():
    assay = read(ASSAY/"summary.json")
    seal = read(ASSAY/"sealed.json")
    if assay["real_sends"] != len(seal) or len(seal) != 6:
        raise ValueError("The registered positive-gate service assay is incomplete")
    outside_transport = {}
    for slot, item in seal.items():
        if (digest(ASSAY/slot/"receipt.json") != item["receipt"]
                or digest(ASSAY/slot/"model_calls.jsonl") != item["call"]):
            raise ValueError("The settled paired transport files changed")
        receipt = read(ASSAY/slot/"receipt.json")
        call, = read_trace_rows(ASSAY/slot/"model_calls.jsonl")[0]
        outside_transport[slot] = receipt["wall_s"] - call["wall_seconds"]
    scale = observed_scale()
    _, single_b, _ = scale["single_s"]
    capture, drive = (scale[k] for k in ("acquire_s", "return_s"))
    fixed_b_path = max(single_b, drive)
    deadline = 240
    paired = {}
    for row in assay["rows"]:
        paired.setdefault(row["block"], {})[row["mode"]] = row
    strata, cases = {}, []
    for block, observations in paired.items():
        if set(observations) != {"joint", "front", "side"}:
            raise ValueError("A service repeat must include each registered arm")
        ac, a, c = (observations[k] for k in ("joint", "front", "side"))
        prefetch_positive = max(a["service_s"], capture) + fixed_b_path + c["service_s"]
        gather_positive = capture + fixed_b_path + ac["service_s"]
        prefetch_negative = max(a["service_s"], capture) + fixed_b_path
        gather_negative = capture + fixed_b_path + a["service_s"]
        strata[block] = {
            "ask_front_during_capture": {
                "B=0": Outcome(prefetch_negative, a["correct"]),
                "B=1": Outcome(prefetch_positive, a["correct"] and c["correct"]),
            },
            "gather_then_B": {
                "B=0": Outcome(gather_negative, a["correct"]),
                "B=1": Outcome(gather_positive, ac["correct"]),
            },
        }
        cases.append(dict(block=block, correct_joint=ac["correct"],
                          correct_singles=a["correct"] and c["correct"],
                          observed_pair_difference_s=a["service_s"]+c["service_s"]-ac["service_s"],
                          max_AC_for_pos_gain_s=max(a["service_s"],capture)+c["service_s"]-capture,
                          max_AC_for_pos_20_percent_s=.8*prefetch_positive-capture-fixed_b_path,
                          modeled_positive_path_s=dict(prefetch=prefetch_positive, deferred=gather_positive)))
    selected, estimates, _ = choose(strata, fallback="ask_front_during_capture",
        legal=("ask_front_during_capture","gather_then_B"), deadline=deadline,min_gain=0,max_success_loss=0)
    result = dict(real_service_sends=len(seal), source_summary_sha256=digest(ASSAY/"summary.json"),
                  source_seal_sha256=digest(ASSAY/"sealed.json"), fixed_b_s=single_b, rows=cases,
                  robust_choice=selected, risk=estimates, new_model_requests=0,
                  seconds_outside_transport_record=outside_transport,
                  scope="Two service repeats on one exposed photo pair. B and movement use old clocks; policy paths are simulated, not native full-task timings.")
    save(OUTPUT.with_name("conditional-serial-fixed-pair-dev02.json"),result)
    print(result)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fixed-pair",action="store_true",help="analyze a completed fixed-photo calibration without dispatching")
    if parser.parse_args().fixed_pair:
        evaluate_fixed_pair()
        return
    raw = observed_scale()
    single = tuple(round(v*TICKS) for v in raw["single_s"])
    move, back = (round(raw[k]*TICKS) for k in ("acquire_s","return_s"))
    bands = [(32, 30), (7, 42), (32, 60)]
    rows = [compare(single,move,back,ab*TICKS,ac*TICKS,p,allowed)
            for (ab,ac),p,allowed in product(bands,(0,.5,1),(False,True))]
    fallback = "ask_front_during_capture"
    groups = {}
    for index,(ab,ac) in enumerate(bands):
        times = [closed_form(raw["single_s"],raw["acquire_s"],raw["return_s"],ab,ac,b,permitted=True)
                 for b in (False, True)]
        groups[f"timing_{index}"] = {k:{str(i):Outcome(t[k], True) for i,t in enumerate(times)} for k in times[0]}
    safe, _, _ = choose(groups, fallback=fallback, legal=tuple(groups["timing_0"]),
                       deadline=240, min_gain=0, max_success_loss=0)
    # A positive instance with an unverified combined response leaves the task
    # incomplete. It cannot gain by timing out early.
    uncertain = groups["timing_0"].copy()
    candidate = "gather_then_B"
    uncertain[candidate] = {**uncertain[candidate], "1":Outcome(43,False)}
    after_risk, risk, _ = choose({"conditional_combined_error": uncertain}, fallback=fallback,
                               legal=tuple(uncertain), deadline=240,min_gain=0,max_success_loss=0)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save(OUTPUT, dict(derived_scale=raw, rows=rows, conservative_choice_across_bands=safe,
                      conservative_choice_when_combined_fails=after_risk, risk=risk,
                      data_type="counterfactual sensitivity, no merged response measured",
                      new_model_requests=0))
    for row in rows:
        if row["p_B"] == .5 and row["early_capture"]:
            print(row["compound_s"], round(row["optimal_s"],3), row["fixed_s"])
    print("Full-gate, matched-action exact checks:",len(rows), "risk choices:",safe,after_risk)


if __name__ == "__main__":
    main()
