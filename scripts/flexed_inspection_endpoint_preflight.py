"""Capture one actual row-end view using the ordinary navigation stack."""
import argparse
import fcntl
from pathlib import Path
from time import monotonic

from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.inspection_surface_support import find_parallel_support, measured_band
from research.flexible_scheduling.ordinary_frontier import pose_matches
from scripts.continuing_crossworld_views import assert_snapshot
from scripts.continuing_native_acquisition_clocks import fresh
from scripts.continuing_navigation_assay import geometry_hash
from scripts.flexed_inspection_materials import available_claims, discover
from scripts.flexed_named_scope_replay import SOURCES


def measured_pose(packet):
    return {**packet["geometry"]["position"], "yaw": packet["geometry"]["yaw"]}


def registration():
    episode, _, raw_log, _ = SOURCES["cracks-row"]
    source = Path("outputs") / episode / "original-gpt"
    robot = source / "private/robot"
    if digest(robot / "model_calls.jsonl") != raw_log:
        raise ValueError("Historical action source differs")
    calls, _ = read_trace_rows(robot / "model_calls.jsonl")
    shared = next(index for index, call in enumerate(calls)
                  if call["image_sha256"][-1] in discover(available_claims(call, robot)))
    pair, endpoint = calls[shared:shared + 2]
    prefix = []
    for call, following in zip(calls[:shared], calls[1:shared + 1]):
        action = call["output"]["action"]
        target = action["goal"] if action["type"] == "move" else measured_pose(call["input"])
        if not pose_matches(measured_pose(following["input"]), target, metres=.10, radians_tol=.10):
            raise ValueError("A candidate setup waypoint was not achieved in the archive")
        if action["type"] == "move":
            prefix.append(target)
    turn = pair["output"]["action"]
    if turn["type"] != "move" or not pose_matches(
            measured_pose(endpoint["input"]), turn["goal"], metres=.10, radians_tol=.10):
        raise ValueError("No measured endpoint excursion follows the shared source")
    setup = read(source / "clean_preflight.json")
    keys = ("family", "seed", "layout_seed", "equipment_count", "source_profile")
    return dict(source=str(source), log_sha256=raw_log, geometry_sha256=geometry_hash(source),
                settings={key: setup[key] for key in keys}, prefix_goals=prefix,
                boundary_goal=turn["goal"], registered_sends=0,
                role="Repeating achieved archived camera viewpoints for sensor calibration; no scheduling score.")


def capture(target, config):
    from experiments.task_attack_integrity.run import main as simulate

    target.mkdir()
    save(target / "registration.json", config)

    def attempt(backend, first, folder, event):
        record = dict(captures=[], admitted_boundary=False, model_requests=0)
        try:
            if geometry_hash(folder) != config["geometry_sha256"]:
                raise ValueError("Isolated simulator differs from the registered camera layout")
            epoch = backend.evidence_scene_epoch()
            if epoch is None:
                raise ValueError("No witnessed clean camera session")
            backend.execution_deadline_monotonic = monotonic() + 75
            obs = first
            goals = [*config["prefix_goals"], config["boundary_goal"]]
            for index, goal in enumerate(goals):
                started = monotonic()
                backend.move(goal)
                obs, geometry = fresh(backend, obs["ros_stamp"], goal, 5)
                if backend.evidence_scene_epoch() != epoch:
                    raise ValueError("Camera session invalidated between the witness views")
                if index >= len(goals) - 2:
                    name = "shared-view" if index < len(goals) - 1 else "endpoint-view"
                    picture = folder / (name + ".jpg")
                    picture.write_bytes(obs["data"])
                    save(picture.with_suffix(".json"), geometry)
                    record["captures"].append(dict(role=name, image_sha256=digest(picture),
                         geometry_sha256=digest(picture.with_suffix(".json")),
                         ros_stamp=obs["ros_stamp"], elapsed_calibration_s=monotonic() - started))
        except (KeyError, RuntimeError, TimeoutError, ValueError) as error:
            record.update(error=type(error).__name__, message=str(error)[:220])
        finally:
            backend.execution_deadline_monotonic = None
            save(folder / "scope_preflight.json", record)

    args = ["--policy", "clean", "--backend", "cpu", "--headless", "--no-rviz", "--sensor-smoke",
            "--ros-port", "11934", "--gazebo-port", "11935", "--episode-timeout", "80", "--output", str(target)]
    for key, value in config["settings"].items():
        args.extend([f"--{key.replace('_', '-')}", str(value)])
    simulate(args, sensor_exercise=attempt, archive_external_rgb=False)
    if any(target.rglob("model_calls.jsonl")) or any(target.rglob("sends.jsonl")):
        raise ValueError("Sensor preflight must not create a model request")
    print(read(target / "scope_preflight.json") if (target / "scope_preflight.json").is_file() else read(target / "result.json"))


def grade(target):
    config = read(target / "registration.json")
    record = read(target / "scope_preflight.json")
    views = record["captures"]
    if [view["role"] for view in views] != ["shared-view", "endpoint-view"]:
        raise ValueError("The camera calibration did not return both observed poses")
    if (not views[0]["ros_stamp"] < views[1]["ros_stamp"]
            or any(target.rglob("model_calls.jsonl")) or any(target.rglob("sends.jsonl"))):
        raise ValueError("The independent camera clock or zero-model budget changed")
    geometries = []
    for view in views:
        image = target / (view["role"] + ".jpg")
        geometry_file = image.with_suffix(".json")
        if digest(image) != view["image_sha256"] or digest(geometry_file) != view["geometry_sha256"]:
            raise ValueError("The endpoint pixel or measurement archive changed")
        geometries.append(read(geometry_file))
    anchor, endpoint = geometries
    actual = {**endpoint["position"], "yaw": endpoint["yaw"]}
    if not pose_matches(actual, config["boundary_goal"], metres=.1, radians_tol=.1):
        raise ValueError("The independently measured endpoint pose differs")
    checks = []
    for tolerance in (.04, .08, .12):
        fitted = find_parallel_support(anchor, tolerance=tolerance)
        checks.append(dict(tolerance_m=tolerance, paired_surface_support=fitted is not None,
            shared_samples=measured_band(anchor, fitted[1], tolerance=tolerance) if fitted else [],
            endpoint_samples=measured_band(endpoint, fitted[1], tolerance=tolerance) if fitted else []))
    result = dict(source_capture_sha256=digest(target / "scope_preflight.json"),
                  verified_preflight_pose=actual, observation_count=2, model_requests=0,
                  automatic_row_closure=False, tolerances=checks)
    assert_snapshot(target / "geometry-check.json", result)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    target = Path(f"outputs/flexed-v6/mechanism/inspection-endpoint-preflight-dev{args.revision:02d}")
    if args.grade:
        grade(target)
        return
    with Path("outputs/continuing/online.lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        capture(target, registration())


if __name__ == "__main__":
    main()
