"""Audit the real residual desk and television judgments on a retained camera frame."""
from pathlib import Path

from experiments.flexible_execution.revision_audit import digest, read
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.natural_frontier import released
from scripts.continuing_crossworld_views import assert_snapshot
from scripts.continuing_native_joint_execution import evidence_claims, reply_findings, runtime_bindings, signature
from scripts.flexed_partial_reply_audit import accepted_prior, open_sealed, roster, span


STUDY = "native-scoped-transfer-dev09"
CASE = "house-56-three-sources"
OUTPUT = Path("outputs/flexed-v6/mechanism/three-view-real-residual-dev01.json")


def audit(archive, row, arm):
    windows = archive["calls"]
    chair, window, desk, television = windows
    pair = {**roster(desk), **roster(television)}
    image, = set(pair.values())
    frame = archive["robot"] / (image + ".jpg")
    frame_hash = digest(frame)
    timings, _ = read_trace_rows(archive["robot"] / "timeline.jsonl")
    capture, = (entry for entry in timings if entry["event"] == "joint_pending_capture"
                and entry["image_sha256"] == frame_hash)
    eligibility = [
        {archive["plan"].fields[i].name for i in released(archive["plan"], accepted_prior(archive, stop))}
        for stop in (1, 2)
    ]
    if (set(pair) != {"书桌", "电视"} or "电视" in eligibility[0] or eligibility[1] != set(pair)
            or ("窗户", roster(window)["窗户"], True) not in reply_findings(window["output"])
            or not window["dispatched_monotonic_seconds"] < capture["monotonic_seconds"]
                   < window["return_monotonic_seconds"] < desk["dispatched_monotonic_seconds"]
            or not desk["return_monotonic_seconds"] < television["dispatched_monotonic_seconds"]
            or desk["image_sha256"] != [frame_hash] or television["image_sha256"] != [frame_hash]
            or not set(pair.items()) <= {claim[:2] for claim in archive["adopted"]}
            or television["output"]["action"]["type"] != "submit"):
        raise ValueError("The actual gate, source availability or terminal outcome differs")
    full = row["whole_s"]
    tail_span = television["return_monotonic_seconds"] - desk["dispatched_monotonic_seconds"]
    service = [span(desk), span(television)]
    return dict(method=arm, receipt_sha256=archive["receipt"], task_seconds=full,
                serial_tail_service_s=service, source_sha256=frame_hash, required_fields=sorted(pair),
                capture_ahead_of_release_s=window["return_monotonic_seconds"] - capture["monotonic_seconds"],
                tail_elapsed_s=tail_span,
                max_pair_service_s_for_20_percent_no_other_changes=sum(service) - .2 * full,
                omitted_local_gap_upper_s=tail_span - sum(service),
                observed_request_order=[list(roster(call)) for call in windows])


def main():
    joint = open_sealed(STUDY, CASE)
    episode = joint["root"].with_name("generic")
    group = episode.parents[1]
    summary = read(group / "summary.json")
    rows = {row["method"]: row for row in summary["rows"] if row["case"] == CASE}
    receipt_path = episode.with_suffix(".receipt.json")
    receipt = digest(receipt_path)
    if (not rows["generic"]["strict"] or receipt != read(group / "sealed.json")[CASE + "/generic"]
            or read(receipt_path)["files"] != signature(episode)):
        raise ValueError("The same-information baseline did not pass its independent score")
    bound, violations, calls = runtime_bindings(episode, joint["plan"], joint["views"])
    adopted = set(evidence_claims(read(episode / "result.json")["report"]["records"]))
    if violations or not adopted <= bound or len(calls) != rows["generic"]["sends"]:
        raise ValueError("Baseline evidence did not retain its recorded provenance")
    generic = {**joint, "root": episode, "robot": episode / "private/robot", "calls": calls,
               "adopted": adopted, "receipt": receipt}
    methods = [audit(archive, rows[method], method)
               for method, archive in (("joint", joint), ("generic", generic))]
    if len({row["source_sha256"] for row in methods}) != 1:
        raise ValueError("Methods did not use the same physical evidence")
    result = dict(methods=methods,
                  method_difference_s=methods[0]["task_seconds"] - methods[1]["task_seconds"],
                  source_released_before_both_reads=True, actual_sends=0,
                  limits="Archived strict runs. The previous strategies already take the right image early. "
                         "Pair delivery, time, and error risk have not been measured here. Threshold is conditional "
                         "on keeping the full observed non-pair path and delivering both fields.")
    assert_snapshot(OUTPUT, result)
    print(result)


if __name__ == "__main__":
    main()
