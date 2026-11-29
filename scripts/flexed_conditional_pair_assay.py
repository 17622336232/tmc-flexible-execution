"""Matched development assay for A+C after an archived B opens C's permission."""
import argparse
from hashlib import sha256
from pathlib import Path

from experiments.flexible_execution.request_budget import RequestBudget
from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.natural_frontier import discover, source_map
from scripts.continuing_crossworld_views import assert_snapshot
from scripts.continuing_native_joint_execution import evidence_claims, independent_observations, signature
from scripts.continuing_paired_rgb import LABELS, PROMPT, predict, slots
from scripts.flexed_v6_terminal_audit import ROOT as ARCHIVE


ROOT = Path("outputs/continuing/flexed-conditional-pair-dev02")
CONFIG = dict(model="gpt-6.1-terra", effort="max", max_total_sends=6, per_call_seconds=120)
FIELDS = dict(front="椅子", side="室内盆栽")
TARGETS = dict(front="Chair", side="indoor potted houseplant; exclude vegetation outside the window")


def bind_sources(case, arm):
    original = ARCHIVE/case["id"]/arm
    sealed = original.with_suffix(".receipt.json")
    if signature(original) != read(sealed)["files"]:
        raise ValueError("The original observation receipt changed")
    robot = original/"private/robot"
    calls = read_trace_rows(robot/"model_calls.jsonl")[0]
    front, gate, dependent = calls
    scopes = [call["input"]["this_request_scope"]["open_for_reading"] for call in calls]
    front_scope, gate_scope, dependent_scope = [row for (row,) in scopes]
    if [row["field"] for row in (front_scope, gate_scope, dependent_scope)] != ["椅子", "窗户", "绿植"]:
        raise ValueError("The parent calls do not have the required field structure")
    frames = dict(front=front_scope["evidence_image_id"], side=gate_scope["evidence_image_id"])
    digests = {view: digest(robot/(name+".jpg")) for view, name in frames.items()}
    gate_result = list(evidence_claims(gate["output"]["records"]))
    if (gate_result != [("窗户", frames["side"], True)]
            or gate["return_monotonic_seconds"] >= dependent["dispatched_monotonic_seconds"]
            or dependent_scope["evidence_image_id"] != frames["side"]
            or front["image_sha256"] != [digests["front"]] or gate["image_sha256"] != [digests["side"]]
            or dependent["image_sha256"] != [digests["side"]]):
        raise ValueError("A same-photo positive gate must have actually returned")
    metadata = [read(robot/(name+".json")) for name in frames.values()]
    views = source_map(discover(case["instruction"]), metadata[0], metadata)
    if any(views.get(name) != view for view, name in frames.items()):
        raise ValueError("The sealed photo is from another viewpoint")
    return dict(image_ids=frames, image_sha256=digests, original=str(original),
                parent_receipt_sha256=digest(sealed), gate_return=gate["return_monotonic_seconds"])


def register():
    case, = read(ARCHIVE/"registration.json")["cases"]
    rows = []
    for index, (arm, order) in enumerate((("joint", ("joint", "front", "side")),
                                          ("generic", ("side", "front", "joint")))):
        bound = bind_sources(case, arm)
        folder = ROOT/"registered_photos"/str(index)
        rows.append(dict(**bound, source=str(folder), house=f"56-repeat-{index+1}",
                         targets=TARGETS, order=list(order)))
    if rows[0]["image_sha256"] != rows[1]["image_sha256"]:
        raise ValueError("This service-repeat assay requires byte-identical inputs")
    registration = dict(config=CONFIG, cases=rows, prompt_sha256=sha256(PROMPT.encode()).hexdigest(),
        meaning="standalone authorized rereading of fixed photos after an observed positive gate. Prior A was already read. The narrowed plant label and the candidate ordering are new.",
        runner_sha256=digest(Path(__file__)), transport_sha256=digest(Path("scripts/continuing_paired_rgb.py")))
    ROOT.mkdir(parents=True, exist_ok=True)
    assert_snapshot(ROOT/"registration.json", registration)
    for row in rows:
        folder = Path(row["source"])
        folder.mkdir(parents=True, exist_ok=True)
        for view, name in row["image_ids"].items():
            destination = folder/(view+".jpg")
            if not destination.exists():
                destination.write_bytes((Path(row["original"])/"private/robot"/(name+".jpg")).read_bytes())
            if digest(destination) != row["image_sha256"][view]:
                raise ValueError("Staged photo differs from the sealed source")
    return registration


def grade(registration):
    ledger, measurements, seal = read_trace_rows(ROOT/"sends.jsonl")[0], [], {}
    for ordinal, (row, mode, slot) in enumerate(slots(registration), start=1):
        folder = ROOT/slot
        receipt = read(folder/"receipt.json")
        call, = read_trace_rows(folder/"model_calls.jsonl")[0]
        expected = tuple(FIELDS) if mode == "joint" else (mode,)
        images = [row["image_sha256"][view] for view in expected]
        recorded = ledger[ordinal-1]
        if (not receipt["sent"] or receipt["raw_sha256"] != digest(folder/"model_calls.jsonl")
                or call["logical_job_attempt"] != ordinal or recorded["reservation"] != ordinal
                or call["image_sha256"] != images or recorded["image_sha256"] != images
                or call["model"] != CONFIG["model"] or call["reasoning_effort"] != CONFIG["effort"]
                or call["instructions_sha256"] != registration["prompt_sha256"]
                or call["input"] != dict(items=[dict(id=v, category=TARGETS[v]) for v in expected])):
            raise ValueError("The response no longer matches the preregistered model input")
        output = call.get("output")
        valid = (isinstance(output, dict) and set(output) == set(expected)
                 and all(isinstance(value, str) and value in LABELS for value in output.values()))
        answer = output if valid else None
        elapsed = call["return_monotonic_seconds"] - call["dispatched_monotonic_seconds"]
        raw_error = call.get("error") or {}
        error = raw_error.get("code") or raw_error.get("type")
        if (receipt["valid"] != valid or receipt["answer"] != answer
                or receipt["service_s"] != elapsed or receipt["error"] != error):
            raise ValueError("Receipt outcome or service clock disagrees with the transport log")
        measurements.append((row, mode, expected, answer or {}, elapsed, error))
        seal[slot] = dict(receipt=digest(folder/"receipt.json"), call=receipt["raw_sha256"])
    if len(ledger) != len(seal):
        raise ValueError("Unexpected model sends")
    assert_snapshot(ROOT/"sealed.json", seal)
    results = []
    case = dict(platform="procthor", score_predicates={"椅子": "Chair", "室内盆栽": "HousePlant"})
    for row, mode, expected, answer, elapsed, error in measurements:
        with independent_observations(case, Path(row["original"])) as assess:
            correct = all(answer.get(view) in ("positive","negative")
                          and (answer[view] == "positive") == assess(row["image_ids"][view], FIELDS[view])
                          for view in expected)
        results.append(dict(block=row["house"], mode=mode, correct=correct, service_s=elapsed,
                            delivered=all(answer.get(v) in ("positive","negative") for v in expected),
                            error=error))
    save(ROOT/"summary.json", dict(real_sends=len(ledger), rows=results, scope=registration["meaning"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("register", "status", "predict", "grade"))
    action = parser.parse_args().action
    reg = register()
    if action == "predict":
        from experiments.flexible_execution.continuing_jobs import unresolved_service_limits
        if unresolved_service_limits(ROOT.parent):
            raise SystemExit("The authorized service still has an unresolved limit receipt.")
        predict(CONFIG, ROOT, reg)
    elif action == "grade":
        grade(reg)
    else:
        ledger = ROOT/"sends.jsonl"
        print(dict(slots=len(list(slots(reg))), receipts=len(list(ROOT.glob("??-*/receipt.json"))),
                   reservations=RequestBudget(ledger, CONFIG["max_total_sends"]).summary()["reserved"]
                   if ledger.exists() else 0,
                   repeated_sources=reg["cases"][0]["image_sha256"] == reg["cases"][1]["image_sha256"]))


if __name__ == "__main__":
    main()
