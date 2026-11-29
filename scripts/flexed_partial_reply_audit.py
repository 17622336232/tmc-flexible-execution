"""Verify archived critical paths and the effect of pricing each missing field."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.flexible_execution.revision_audit import digest, read
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.cross_source_workflow import CrossSourceWorkflow
from research.flexible_scheduling.event_workflow import ALWAYS, Dispatch, UNKNOWN
from research.flexible_scheduling.native_continuation import proposal_plan
from research.flexible_scheduling.native_frontier_adapter import scheduling_state
from research.flexible_scheduling.native_joint_execution import NativeJointExecution, NativePlanner
from research.flexible_scheduling.natural_frontier import discover, released, source_map
from scripts.continuing_crossworld_views import assert_snapshot
from scripts.continuing_native_joint_execution import evidence_claims, reply_findings, runtime_bindings, signature


OUTPUT = Path("outputs/flexed-v6/mechanism/partial-reply-critical-path-dev01.json")
ARCHIVES = Path("outputs/continuing")
HOUSE = ("native-order-branches-dev07", "house-29-expensive-optional")
WAREHOUSE = ("native-shared-source-dev06", "warehouse-shared-source")


def open_sealed(study, case_id):
    group = ARCHIVES / study
    config = Path("config") / (study.replace("-", "_") + ".json")
    registration = read(group / "registration.json")
    case, = (case for case in registration["cases"] if case["id"] == case_id)
    root = group / case_id / "joint"
    receipt = root.with_suffix(".receipt.json")
    previous = read(group / "summary.json")
    row, = (row for row in previous["rows"] if row["case"] == case_id and row["method"] == "joint")
    if (digest(config) != registration["config"] or previous["sealed_sha256"] != digest(group / "sealed.json")
            or read(group / "sealed.json")[case_id + "/joint"] != digest(receipt)
            or read(receipt)["files"] != signature(root) or not row["strict"]):
        raise ValueError("Expected an unchanged, independently accepted archived task")
    robot = root / "private/robot"
    plan = discover(case.get("referee_task", case["instruction"]))
    frames = [read(path) for path in sorted(robot.glob("onboard_*.json"))]
    views = source_map(plan, frames[0], frames)
    bound, violations, calls = runtime_bindings(root, plan, views)
    adopted = set(evidence_claims(read(root / "result.json")["report"]["records"]))
    if violations or not adopted <= bound or len(calls) != row["sends"]:
        raise ValueError("Archived evidence provenance is inconsistent")
    return dict(root=root, robot=robot, receipt=digest(receipt), task=case["instruction"],
                plan=plan, views=views, adopted=adopted, calls=calls, whole_s=row["whole_s"])


def span(call):
    return call["return_monotonic_seconds"] - call["dispatched_monotonic_seconds"]


def roster(call):
    return {row["field"]: row["evidence_image_id"]
            for row in call["input"]["this_request_scope"]["open_for_reading"]}


def accepted_prior(archive, stop):
    fields = {field.name: i for i, field in enumerate(archive["plan"].fields)}
    calls = archive["calls"]
    prior = {}
    for call in calls[:stop]:
        if call["return_monotonic_seconds"] >= calls[stop]["dispatched_monotonic_seconds"]:
            raise ValueError("A prior used here has not returned")
        for fact in reply_findings(call["output"]):
            if fact in archive["adopted"]:
                prior[fields[fact[0]]] = fact[2]
    return prior


def critical_path(archive, count, replacements):
    removed = sum(span(call) for call in replacements)
    return dict(receipt_sha256=archive["receipt"], complete_task_seconds=archive["whole_s"],
                archived_calls=len(archive["calls"]), affected_calls=count,
                original_service_seconds=removed,
                maximum_replacement_service_for_20pct=removed - .2 * archive["whole_s"],
                zero_service_upper_bound_fraction=removed / archive["whole_s"])


def house_evidence(house):
    first, pair, retry = house["calls"]
    single = roster(retry)
    expected = roster(pair)
    sofa, = (fact for fact in reply_findings(pair["output"]) if fact in house["adopted"])
    window, = {fact for fact in reply_findings(retry["output"]) if fact[0] == "窗户"}
    plan = house["plan"]
    if (set(expected) != {"窗户", "沙发"} or len(set(expected.values())) != 1
            or set(single) != {"窗户"} or pair["image_sha256"] != retry["image_sha256"]
            or sofa[:2] != ("沙发", expected["沙发"]) or window[:2] != ("窗户", single["窗户"])
            or window not in house["adopted"] or
            {plan.fields[i].name for i in released(plan, accepted_prior(house, 1))} != set(expected)):
        raise ValueError("The actual pair and single-field continuation differ")
    return dict(**critical_path(house, 2, (first, pair)), first_seconds=span(first),
                joint_seconds=span(pair), followup_seconds=span(retry),
                photo_sha256=pair["image_sha256"][0], returned_first=["沙发"], missing_first=["窗户"])


def warehouse_evidence(warehouse):
    _, blue, green, white = warehouse["calls"]
    pair = {**roster(green), **roster(white)}
    photo, = set(pair.values())
    path = warehouse["robot"] / (photo + ".jpg")
    metadata = read(path.with_suffix(".json"))
    image_hash = digest(path)
    camera = read_trace_rows(warehouse["robot"] / "timeline.jsonl")[0]
    captured, = (row["monotonic_seconds"] for row in camera
                 if row["event"] == "joint_pending_capture" and row.get("image_sha256") == image_hash
                 and row.get("capture_ros") == metadata["ros_stamp"])
    plan = warehouse["plan"]
    blue_return = blue["return_monotonic_seconds"]
    if (set(pair) != {"绿色货箱", "白色货箱"}
            or {plan.fields[i].name for i in released(plan, accepted_prior(warehouse, 2))} != set(pair)
            or not captured < blue_return < green["dispatched_monotonic_seconds"]
            or {image_hash} != set(green["image_sha256"]) or image_hash not in white["image_sha256"]
            or not set(pair.items()) <= {fact[:2] for fact in warehouse["adopted"]}
            or white["output"]["action"]["type"] != "submit"):
        raise ValueError("The common source and release must precede either reading")
    return dict(**critical_path(warehouse, 2, (green, white)), fields=sorted(pair), photo_sha256=image_hash,
                first_seconds=span(green), second_seconds=span(white),
                recorded_final_request_attachments=len(white["image_sha256"]),
                captured_monotonic=captured, ready_after_blue_monotonic=blue_return,
                live_joint_request_observed=False)


def house_sensitivity(house, clocks):
    rows = []
    # The house provides the cost of the joint reply and the follow-up window read.
    # The sofa service and both partial frequencies are interventions.
    with TemporaryDirectory() as folder:
        for omission in ("窗户", "沙发", None):
            calibration = dict(fields=[dict(name=name, view="front") for name in ("窗户", "沙发")],
                               returned_fields=[["窗户", "沙发"]] * 3 + [
                                   [name for name in ("窗户", "沙发") if name != omission]])
            prices = dict(travel_s=[[0, 1], [1, 0]], photo_s=.12,
                          single_s=clocks["followup_seconds"], same_s=clocks["joint_seconds"], cross_s=130,
                          scoped_service_history=[dict(fields=[dict(name="沙发", view="front")],
                            observations=[dict(seconds=35, delivered=True)] * 8)],
                          scoped_delivery_history=[calibration] if omission else [])
            # Both solvers use the same rounded cost after mixing the 35s sofa
            # scenario with the common single-read prior based on the window.
            baseline = NativeJointExecution(house["task"], Path(folder), None, "joint", prices)
            baseline.observer.prior = accepted_prior(house, 1)
            names = {i: f.name for i, f in enumerate(baseline.observer.plan.fields)}
            mission, state = scheduling_state(baseline.observer, {"front"}, "front", ((0,100),(100,0)),
                                               (12,12), (0,round(clocks["followup_seconds"]*100),
                                                           round(clocks["joint_seconds"]*100)))
            delivered, exhausted = baseline.delivery_profiles(mission, cross_enabled=False)
            assert not exhausted
            costs = {key: prices[key+"_s"] for key in ("single","same","cross")}
            overrides = baseline.scoped_read_prices(mission,costs,130,lambda seconds: round(100*seconds),
                                                     cross_enabled=False)
            model = CrossSourceWorkflow(mission, read_prices=overrides, partial_replies=delivered)
            planners = [NativePlanner(model, quotient=quotient) for quotient in (True, False)]
            policies = [p.solve(state) for p in planners]

            @lru_cache(None)
            def exact(current):
                if model.complete(current):
                    return 0.
                return min(t + sum(prob*exact(nxt) for prob, nxt in after)
                           for action in planners[1].options(current)
                           for t, after in (model.successors(current, action),))

            choice, = policies[0]["action"].reads
            assert all(p["proved"] and abs(p["value_ticks"] - exact(state)) < 1e-8 for p in policies)
            assert policies[0]["action"] == policies[1]["action"]
            for mode in ("joint", "generic"):
                live = NativeJointExecution(house["task"], Path(folder), None, mode, prices)
                live.observer.prior = baseline.observer.prior.copy()
                action, _, forecast = live.planned({"held": "front"}, "front", 130)
                assert action == policies[0]["action"] and abs(forecast["expected_remaining_s"]-exact(state)/100)<1e-8
            selected = [name for i, name in names.items() if choice[1] & (1 << i)]
            if bool(len(selected) == 2) != (omission != "窗户"):
                raise ValueError("The policy failed to account for the actual cost of the missing field")
            rows.append(dict(omitted_field=omission, expected_seconds=exact(state)/100, selected_fields=selected,
                             sofa_single_seconds=next(iter(overrides.values()))/100,
                             exact_generic_agrees=True, exact_states=exact.cache_info().currsize))
    return rows


def condition_check(warehouse):
    with TemporaryDirectory() as folder:
        watch = NativeJointExecution(warehouse["task"], Path(folder), None, "joint", dict(travel_s=[[0,1],[1,0]]))
        first = warehouse["calls"][0]
        watch.observer.plan = proposal_plan(warehouse["task"], first["output"],
                                            {first["input"]["current_image_id"]: "front"})
        if watch.observer.plan is None:
            raise ValueError("The archived ordinary response no longer supports its recovered work")
        watch.observer.prior = accepted_prior(warehouse, 1)
        mission, state = scheduling_state(watch.observer, {"front", "side"}, "side", ((0,100),(100,0)),
                                           (12,12), (0,500,600))
        names = {f.name: i for i, f in enumerate(watch.observer.plan.fields)}
        blue, green, white = (names[name] for name in ("蓝色货箱", "绿色货箱", "白色货箱"))
        front = mission.names.index("front")
        # Green belongs to the other image. Pair only where both photos are held.
        pair = (len(mission.names), (1<<blue) | (1<<green))
        model = CrossSourceWorkflow(mission, 610, partial_replies={pair: (
            (0, .2), (1<<green, .3), (pair[1], .5))})
        action = Dispatch(reads=(pair,))
        assert state.raw & (1<<front) and action in model.dispatches(state)
        _, branches = model.successors(state, action)
        outcome_mass = {}
        for probability, child in branches:
            value = child.values[blue]
            ready = model.guards(child.values)[white] == ALWAYS
            if ready != (value == 1):
                raise ValueError("An omitted parent cannot release a conditional read")
            if child.values[green] == UNKNOWN:
                assert value == UNKNOWN and action not in model.dispatches(child)
                assert any(a.reads == ((front, 1<<blue),) for a in model.dispatches(child))
            key = "blue_missing" if value == UNKNOWN else "blue_true" if value == 1 else "blue_false"
            outcome_mass[key] = outcome_mass.get(key, 0) + probability
        assert outcome_mass == {"blue_missing": .5, "blue_false": .25, "blue_true": .25}
        return dict(mass=outcome_mass, white_released_only_by_returned_true=True,
                    zero_delivery_leaves_singles_available=True)


def main():
    house = open_sealed(*HOUSE)
    warehouse = open_sealed(*WAREHOUSE)
    measured = house_evidence(house)
    result = dict(real_archive=dict(house_29=measured, warehouse=warehouse_evidence(warehouse)),
                  controlled_expected_cost=house_sensitivity(house, measured),
                  controlled_permission=condition_check(warehouse), new_requests=0,
                  limitations=["Archived development. Replacement costs and correctness were not measured.",
                               "Controlled missing-field frequencies and sofa cost are not learned estimates.",
                               "The current model uses one service clock for the pair and does not model transport timeouts."])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    assert_snapshot(OUTPUT, result)
    print(result)


if __name__ == "__main__":
    main()
