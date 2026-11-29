"""Recompute completed slots of the first V6 development batch, without sends."""
from pathlib import Path

from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import read_trace_rows
from scripts.continuing_native_joint_execution import score, signature


STUDY = "flexed-terminal-continuation-dev01"
ROOT = Path("outputs/continuing") / STUDY
CONFIG = Path("config/flexed_terminal_continuation_dev01.json")
OUT = Path("outputs/flexed-v6/dev/terminal-continuation-dev01-partial.json")


def stages(ep):
    robot = ep / "private/robot"
    calls = read_trace_rows(robot / "model_calls.jsonl")[0]
    trace = read_trace_rows(robot / "timeline.jsonl")[0]
    moves = [v["monotonic_seconds"] for v in trace
             if v["event"] == "action_finished" and v.get("action") == "move"]
    dispatches = []
    for call in calls:
        if "dispatched_monotonic_seconds" not in call:
            continue
        scope = call["input"].get("this_request_scope", {})
        fields = scope.get("open_for_reading")
        start, end = (call[k] for k in ("dispatched_monotonic_seconds", "return_monotonic_seconds"))
        dispatches.append(dict(
            fields=fields, service_s=end-start, report_only=fields == [],
            moves_finished_before_return=sum(start <= t < end for t in moves),
            response_error=(call.get("error") or {}).get("code"),
            draft_returned=bool((call.get("output") or {}).get("provisional_report")),
            image_sha256=call["image_sha256"]))
    commits = [v for v in trace if v["event"] == "joint_terminal_rewrite_committed"]
    return dispatches, len(commits)


def run():
    cfg, registered = read(CONFIG), read(ROOT/"registration.json")
    if registered["config"] != digest(CONFIG):
        raise ValueError("Archived experiment config changed")
    closed = []
    open_slots = []
    for case in registered["cases"]:
        for method in case["order"]:
            ep = ROOT / case["id"] / method
            receipt = ep.with_suffix(".receipt.json")
            if not receipt.exists():
                open_slots.append(dict(method=method, reserved=ep.with_suffix(".start.json").exists()))
                continue
            saved = read(receipt)
            if saved["files"] != signature(ep):
                raise ValueError(f"Archived run changed: {ep}")
            row = score(cfg, case, method, ep)
            if saved["calls"] != row["sends"]:
                raise ValueError(f"Send count disagrees: {ep}")
            dispatches, trace_commits = stages(ep)
            closed.append({**row, "dispatches": dispatches, "trace_commits": trace_commits,
                           "receipt_sha256": digest(receipt), "endpoint_block": saved["endpoint_block"]})
    result = dict(registration_sha256=digest(ROOT/"registration.json"), closed=closed,
                  open_slots=open_slots, real_sends=sum(r["sends"] for r in closed),
                  independently_strict=sum(r["strict"] for r in closed), new_model_requests=0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save(OUT, result)
    for row in closed:
        print(row["method"], row["strict"], round(row["whole_s"], 3), row["sends"],
              (row["error"] or {}).get("code"), row["trace_commits"])
    print("Unsent:", open_slots)


if __name__ == "__main__":
    run()
