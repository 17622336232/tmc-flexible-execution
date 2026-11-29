"""Audit sealed source-choice development rounds without model requests."""
import argparse
from pathlib import Path

from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.natural_frontier import discover, source_map
from scripts.continuing_native_joint_execution import runtime_bindings, score, signature


def audit_round(config, case, method, episode):
    receipt = episode.with_suffix(".receipt.json")
    if not receipt.is_file():
        return dict(case=case["id"], method=method, settled=False)
    if read(receipt)["files"] != signature(episode):
        raise ValueError("Source-choice episode differs from its sealed receipt")
    row = score(config, case, method, episode)
    robot = episode / "private/robot"
    frame_files = sorted(robot.glob("onboard_[0-9]*.json"))
    row.update(settled=True, receipt_sha256=digest(receipt))
    if not frame_files:
        return row

    frames = [read(path) for path in frame_files]
    plan = discover(case.get("referee_task", case["instruction"]))
    poses = source_map(plan, frames[0], frames)
    _, _, calls = runtime_bindings(episode, plan, poses)
    intervals = [call for call in calls if "dispatched_monotonic_seconds" in call]
    events = read_trace_rows(robot / "timeline.jsonl")[0]
    pending = row.get("pending_captures", [])
    row["captured_views"] = [{"photo": frame["image_id"], "view": poses.get(frame["image_id"]),
                              "sha256": frame["sha256"]} for frame in frames]
    row["pending_movement_destinations"] = [
        source_map(plan, frames[0], [dict(image_id="target", yaw=event["action"]["goal"]["yaw"],
            position={axis: event["action"]["goal"][axis] for axis in ("x", "y", "z")})]).get("target")
        for event in events if event["event"] == "joint_motion_during_request"
    ]
    row["dispatched_requests"] = [
        dict(seconds=call["return_monotonic_seconds"] - call["dispatched_monotonic_seconds"],
             error=(call.get("error") or {}).get("code"), photo_sha256=call["image_sha256"])
        for call in intervals
    ]
    if row.get("actual_service_s") is not None:
        row["outside_request_seconds"] = row["whole_s"] - row["actual_service_s"]
    row["chosen_source_chain"] = []
    for event in events:
        if event["event"] != "joint_alternative_photo_selected":
            continue
        field, photo = event["field"], event["image_id"]
        conditional = [entry for entry in row["conditioned_evidence_reads"]
                       if entry["field"] == field and entry["image"] == photo]
        captures = [capture for capture in pending if capture["image_id"] == photo
                    and capture["completed_with_request_pending"] and capture["preserved"]]
        adopted = any(f == field and p == photo for f, p, _ in row["submission_sources"])
        row["chosen_source_chain"].append(dict(
            field=field, photo=photo, view=poses.get(photo), permitted_views=event["allowed_views"],
            actual_pending_capture=bool(captures), confirmed_condition_before_dispatch=conditional,
            cited_in_final=adopted, verified_whole_chain=row["strict"] and bool(captures) and adopted
            and any(entry["result_bound"] and entry["all_fields_adopted"] for entry in conditional),
        ))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/continuing/flexed-alternative-source-dev05"))
    parser.add_argument("--config", type=Path, default=Path("config/flexed_alternative_source_dev05.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    registration = args.root / "registration.json"
    protocol = read(registration)
    if protocol["config"] != digest(args.config):
        raise ValueError("Source-choice protocol changed")
    config = read(args.config)
    rows = [audit_round(config, case, method, args.root / case["id"] / method)
            for case in protocol["cases"] for method in case["order"]]
    data = dict(registration_sha256=digest(registration), rows=rows,
                settled=sum(row["settled"] for row in rows),
                strict=sum(row.get("strict", False) for row in rows),
                actual_sends=sum(row.get("sends", 0) for row in rows))
    if args.output:
        save(args.output, data)
    for row in rows:
        print(row["case"], row["method"], row["settled"], row.get("strict"),
              row.get("whole_s"), row.get("sends"),
              [(choice["view"], choice["verified_whole_chain"])
               for choice in row.get("chosen_source_chain", [])])


if __name__ == "__main__":
    main()
