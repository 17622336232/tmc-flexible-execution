"""Check actual inspection band support without certifying unseen row ends."""
import argparse
from pathlib import Path

from experiments.flexible_execution.revision_audit import digest, save
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.inspection_surface_support import find_parallel_support, measured_band
from scripts.flexed_inspection_materials import available_claims, discover
from scripts.flexed_named_scope_replay import SOURCES


def inspect(source):
    episode, _, raw_log, _ = SOURCES[source]
    camera = Path("outputs") / episode / "original-gpt/private/robot"
    path = camera / "model_calls.jsonl"
    if digest(path) != raw_log:
        raise ValueError("Camera evidence does not match its original call log")
    calls, _ = read_trace_rows(path)
    outcomes = []
    for tolerance in (.04, .08, .12):
        support = None
        frames = []
        for call in calls:
            view = call["input"]["current_image_id"]
            geometry = call["input"]["geometry"]
            observed = available_claims(call, camera)
            shared = discover(observed)
            current_hash = call["image_sha256"][-1]
            if support is None and current_hash in shared:
                support = find_parallel_support(geometry, tolerance=tolerance)
                if support is not None:
                    anchor = view
            if support is not None:
                frames.append(dict(image_id=view, image_sha256=current_hash, anchor=anchor,
                                   bands=measured_band(geometry, support[1], tolerance=tolerance),
                                   original_action=call["output"]["action"]["type"]))
        outcomes.append(dict(tolerance_m=tolerance, frames=frames))
    return dict(source=source, original_log_sha256=raw_log, outcomes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, default=2)
    args = parser.parse_args()
    destination = Path(f"outputs/flexed-v6/mechanism/inspection-surface-dev{args.revision:02d}.json")
    if destination.exists():
        raise ValueError("The archived output already exists")
    rows = [inspect(source) for source in SOURCES]
    result = dict(archives=rows, actual_new_sends=0, closed_open_rows=0,
                  scope="Retrospective sensor support. Shared typed observations nominate the anchor. "
                        "A background label represents two grid medians near the fitted plane. "
                        "Neither the samples nor their adjacency establish continuous visibility or an endpoint.")
    save(destination, result)
    print([(row["source"], [
        (case["tolerance_m"], [(frame["image_id"], frame["bands"][0], frame["bands"][-1])
                               for frame in case["frames"]]) for case in row["outcomes"]]) for row in rows])


if __name__ == "__main__":
    main()
