"""Use sealed timing scales to test when choosing a photo can remove a serial call."""
from argparse import ArgumentParser
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import isclose
from pathlib import Path

from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.cross_source_workflow import CrossSourceWorkflow, read_assignment
from research.flexible_scheduling.event_policy import order
from research.flexible_scheduling.event_workflow import indices
from research.flexible_scheduling.native_frontier_adapter import NativeFrontierObserver, scheduling_state
from research.flexible_scheduling.native_joint_execution import NativePlanner
from research.flexible_scheduling.natural_frontier import discover
from scripts.continuing_native_joint_execution import signature

ROOT = Path("outputs/continuing/flexed-alternative-source-dev05")
SCALE = 1000
TASK = (
    "正面指起始朝向。原地从起始朝向向左转90度为左侧。{first}。"
    "也看看左侧照片里有没有窗户。如果左侧有窗户，再看看左侧照片里有没有电视。"
    "{permission}在等待时提前拍摄左侧照片。最后恢复起始朝向。分别报告各项结果。每项附实拍照片。"
)
CHOOSE = "从正面或左侧任选一张照片，看看里面有没有椅子"
FIXED = "看看正面照片里有没有椅子"


def ticks(seconds):
    return max(1, round(SCALE * seconds))


def observed_scale():
    episode = ROOT / "house-56-user-permits-alternative/joint"
    receipt = episode.with_suffix(".receipt.json")
    if read(receipt)["files"] != signature(episode):
        raise ValueError("The timing episode has changed")
    robot = episode / "private/robot"
    calls = read_trace_rows(robot / "model_calls.jsonl")[0]
    names = tuple(call["input"]["this_request_scope"]["open_for_reading"][0]["field"] for call in calls)
    if names != ("椅子", "窗户", "电视") or any(call.get("error") for call in calls):
        raise ValueError("This sensitivity analysis requires a complete three-read timing source")
    events = read_trace_rows(robot / "timeline.jsonl")[0]
    def time_of(step, label):
        return next(event["monotonic_seconds"] for event in events
                    if event["step"] == step and event["event"] == label)
    return dict(
        receipt_sha256=digest(receipt),
        singles=[call["return_monotonic_seconds"] - call["dispatched_monotonic_seconds"] for call in calls],
        turn_left=time_of(1, "action_finished") - time_of(1, "action_started"),
        capture=time_of(1, "joint_pending_capture") - time_of(1, "action_finished"),
        return_front=time_of(2, "action_finished") - time_of(2, "action_started"),
    )


def compare(scale, same_s, cross_s, can_choose, early, p_gate):
    instruction = TASK.format(first=CHOOSE if can_choose else FIXED, permission="可以" if early else "不允许")
    observer = NativeFrontierObserver(instruction)
    singles = [ticks(t) for t in scale["singles"]]
    same, cross = ticks(same_s), ticks(cross_s)
    move = ((0, ticks(scale["turn_left"])), (ticks(scale["return_front"]), 0))
    mission, state = scheduling_state(observer, {"front"}, "front", move,
                                      (ticks(scale["capture"]),) * 2, (0, min(singles), same))
    mission = replace(mission, queries=(mission.queries[0], replace(mission.queries[1], prior=p_gate),
                                       mission.queries[2]))
    graph = CrossSourceWorkflow(mission, cross, read_prices={
        (site, 1 << index): singles[index] for index, query in enumerate(mission.queries) for site in query.sites
    })
    planners = [NativePlanner(graph, quotient=merge, calibrated_return=True) for merge in (False, True)]

    @lru_cache(None)
    def exact(current):
        if graph.complete(current):
            return 0, None
        scored = []
        for action in planners[0].options(current):
            elapsed, outcomes = graph.successors(current, action)
            value = elapsed + sum(p * exact(child)[0] for p, child in outcomes)
            scored.append((value, order(action), action))
        value, _, action = min(scored)
        return value, action

    best, _ = exact(state)
    result = [planner.solve(state, budget=256) for planner in planners]
    if any(not row["proved"] or not isclose(row["value_ticks"], best) for row in result):
        raise AssertionError("A matched planner does not reproduce exact enumeration")

    def trace(gate):
        current = state
        reveals = (False, gate, False)
        requests, motions, total = [], [], 0
        while not graph.complete(current):
            _, action = exact(current)
            for source, mask in action.reads:
                assignments = read_assignment(mission.queries, len(mission.names), source, mask)
                if any(index == 2 for index, _ in assignments) and current.values[1] != 1:
                    raise AssertionError("A dependent request was sent before its gate returned")
                requests.append([(observer.plan.fields[index].name, mission.names[site])
                                 for index, site in assignments])
            if action.motion:
                motions.append((mission.names[action.motion[0]], action.motion[1]))
            elapsed, current, arrived = graph.step(current, action)
            values = list(current.values)
            for _, mask in arrived:
                for index in indices(mask):
                    values[index] = int(reveals[index])
            current = replace(current, values=tuple(values))
            total += elapsed
        return dict(requests=requests, motions=motions, seconds=total/SCALE)

    return dict(expected_s=best/SCALE, expanded=[row["expanded"] for row in result],
                different_first_action=result[0]["action"] != result[1]["action"],
                yes=trace(True), no=trace(False))


def needed_success(fixed_seconds, proposed_seconds, cap, fixed_success, relative_target):
    """Success probability needed for a target expected capped completion time."""
    fixed_restricted = fixed_success * fixed_seconds + (1 - fixed_success) * cap
    return (cap - relative_target * fixed_restricted) / (cap - proposed_seconds)


def bounded_switch_cost(scale):
    parent = ROOT.parent
    partial = read(parent/"flexed-explicit-source-uncertainty-dev09/summary.json")
    continuation = read(parent/"flexed-switch-continuation-dev10/summary.json")
    if not (partial["explicit_source_uncertainty"] and partial["window_correct"] and continuation["strict"]):
        raise ValueError("The timing bound requires a validated partial reply and a strict staged continuation")
    if continuation["natural_full_task"] or partial["whole_task"]:
        raise ValueError("Do not treat separate staged timings as a natural full episode")
    move = scale["turn_left"]+scale["capture"]
    initial, joined = partial["service_s"], continuation["service_s"]
    serial = sum(scale["singles"])
    twenty = .8*serial
    return dict(
        source_receipts={
            "serial":scale["receipt_sha256"], "partial":partial["receipt_sha256"],
            "continuation":digest(parent/"flexed-switch-continuation-dev10/receipt.json"),
        },
        first_move_and_capture_s=move, partial_service_s=initial, new_cross_service_s=joined,
        original_three_read_service_s=serial, observed_two_services_s=initial+joined,
        staged_shortest_path_under_observed_clocks_s=move+initial+joined,
        twenty_percent_target_s=twenty, cross_service_limit_for_target_s=twenty-move-initial,
        first_pair_limit_for_target_at_observed_cross_s=twenty-move-joined,
        estimated_scope="Measured clocks from separate outputs inserted into a positive gate schedule. "
            "No online whole-task effect is estimated; baseline uses service only, common preparation omitted.",
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/flexed-v6/mechanism/source-and-merge-dev01.json"))
    parser.add_argument("--switch-cost", action="store_true")
    args = parser.parse_args()
    scale = observed_scale()
    if args.switch_cost:
        out = args.output.with_name("source-switch-cost-dev01.json")
        data = bounded_switch_cost(scale)
        shortfall = data["new_cross_service_s"] > data["cross_service_limit_for_target_s"]
        save(out, {**data, "twenty_percent_unattained_at_observed_split_clocks":shortfall, "new_requests":0})
        print(data)
        return
    rows = []
    for same_s, cross_s, early, p_gate in product((5, 8, 12, 18, 40, 110), (6, 101.4),
                                                 (True, False), (.2, .8)):
        fixed = compare(scale, same_s, cross_s, False, early, p_gate)
        alternative = compare(scale, same_s, cross_s, True, early, p_gate)
        rows.append(dict(same_s=same_s, cross_s=cross_s, early_capture=early, p_gate=p_gate,
                         fixed=fixed, alternative=alternative,
                         expected_reduction=(fixed["expected_s"]-alternative["expected_s"])/fixed["expected_s"]))
    example = next(row for row in rows if row["same_s"] == 8 and row["cross_s"] > 100
                   and row["early_capture"] and row["p_gate"] == .8)
    fixed_s, chosen_s = (example[key]["yes"]["seconds"] for key in ("fixed", "alternative"))
    risk = dict(
        scope="positive-window path, 8 s same-photo reading; failures score 240 s without retry; conditional hypothetical",
        fixed_s=fixed_s, chosen_s=chosen_s,
        success_needed_for_twenty_percent={
            str(prob): needed_success(fixed_s, chosen_s, 240, prob, .8) for prob in (.8, .9, 1)
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, dict(observed_seconds=scale, hypothetical_same_cross_and_branch_probabilities=True,
                           single_costs_transferred_between_allowed_views=True,
                           model_delivery_assumed_for_route_comparison=True, risk_example=risk, real_sends=0, rows=rows))
    print(dict(configurations=len(rows), lower=sum(row["expected_reduction"] > 1e-8 for row in rows),
               exact_matched_agreements=2*len(rows), max_expected_reduction=max(row["expected_reduction"] for row in rows)))


if __name__ == "__main__":
    main()
