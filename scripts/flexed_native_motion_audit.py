"""Compare cold preflight motion costs with earlier sealed native actions."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median

from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.natural_frontier import discover, source_map
from scripts.continuing_native_joint_execution import signature

ROOT = Path("outputs/continuing")
STUDIES = (
    "native-three-views-dev08", "native-scoped-transfer-dev09", "flexed-signed-condition-dev03",
    "flexed-terminal-record-dev04", "flexed-alternative-source-dev05",
)


def rows_in_episode(case, method, episode):
    receipt = episode.with_suffix(".receipt.json")
    if not receipt.is_file():
        return []
    if read(receipt)["files"] != signature(episode):
        raise ValueError("Archived native motion receipt differs from current files")
    robot = episode / "private/robot"
    required = [robot / name for name in ("timeline.jsonl", "sends.jsonl", "model_calls.jsonl")]
    if not all(path.is_file() for path in required):
        return []
    events, sends, calls = [read_trace_rows(path)[0] for path in required]
    first = next((call for call in calls if "dispatched_monotonic_seconds" in call), None)
    if first is None:
        return []
    reservation = sends[first["logical_job_attempt"] - 1]
    offset = reservation["wall"] - first["dispatched_monotonic_seconds"]
    frames = [read(path) for path in sorted(robot.glob("onboard_[0-9]*.json"))]
    if not frames:
        return []
    plan = discover(case.get("referee_task", case["instruction"]))
    views = source_map(plan, frames[0], frames)
    angles = {name: angle for name, angle, _ in plan.viewpoints}
    commands = {event["step"]: event for event in events if event["event"] == "joint_plan"}
    starts = defaultdict(list)
    ends = defaultdict(list)
    captures = {}
    for event in events:
        step = event["step"]
        if event["event"] == "action_started" and event["action"] == "move":
            starts[step].append(event)
        elif event["event"] == "action_finished" and event["action"] == "move":
            ends[step].append(event)
        elif event["event"] == "joint_pending_capture":
            captures[step] = event

    out = []
    for step, command in commands.items():
        if not command["move"] or len(starts[step]) != 1 or len(ends[step]) != 1 or not ends[step][0]["ok"]:
            continue
        source = views.get(command["current_image_id"])
        goal = command["move"]["goal"]
        target = source_map(plan, frames[0], [dict(image_id="goal", yaw=goal["yaw"],
                              position={axis: goal[axis] for axis in ("x", "y", "z")})]).get("goal")
        if source not in angles or target not in angles or source == target:
            continue
        start, end = starts[step][0]["monotonic_seconds"], ends[step][0]["monotonic_seconds"]
        if start >= end or abs(start - command["monotonic_seconds"]) > 1:
            continue
        price = case["prices"]["travel_s"][plan.views.index(source)][plan.views.index(target)]
        capture = captures.get(step, {})
        shutter = capture["monotonic_seconds"] - capture["started_monotonic_seconds"] if capture else None
        out.append(dict(case=case["id"], method=method, world=case["world"], step=step,
                        source=angles[source], target=angles[target], start_wall_s=start+offset,
                        end_wall_s=end+offset, seconds=end-start, expected_s=price,
                        capture_s=shutter, capture_expected_s=case["prices"]["photo_s"],
                        receipt_sha256=digest(receipt)))
    return out


def forecast(rows):
    history = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["start_wall_s"]):
        cohort = history[row["world"], row["source"], row["target"]]
        prior = [x["seconds"] for x in cohort if x["end_wall_s"]+1 < row["start_wall_s"]]
        row["prior_native_actions"] = len(prior)
        row["causal_expected_s"] = median(prior[-5:]) if len(prior) >= 2 else row["expected_s"]
        cohort.append(row)
    paired = [row for row in rows if row["prior_native_actions"] >= 2]
    return dict(
        eligible=len(paired),
        median_error_s={key: median(abs(row["seconds"]-row[key]) for row in paired) if paired else None
                        for key in ("expected_s", "causal_expected_s")},
        median_relative_error={key: median(abs(row["seconds"]-row[key])/row["seconds"] for row in paired)
                               if paired else None for key in ("expected_s", "causal_expected_s")},
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/flexed-v6/mechanism/native-motion-prices-dev01.json"))
    args = parser.parse_args()
    measurements = []
    for study in STUDIES:
        parent = ROOT / study
        for case in read(parent / "registration.json")["cases"]:
            if case["platform"] == "procthor":
                for method in case["order"]:
                    for row in rows_in_episode(case, method, parent / case["id"] / method):
                        measurements.append(dict(study=study, **row))
    quality = forecast(measurements)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, dict(rows=measurements, forecast=quality, total=len(measurements), new_requests=0,
                           scope="same public static house, relative headings, native move feedback"))
    print(dict(measurements=len(measurements), **quality))


if __name__ == "__main__":
    main()
