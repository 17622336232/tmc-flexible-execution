"""Check a specific newly enabled two-field reading on a sealed public image."""
import argparse
from hashlib import sha256
from pathlib import Path

from experiments.flexible_execution.adapters.original_controller import upstream
from experiments.flexible_execution.revision_audit import digest, read
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.native_joint_execution import (
    HISTORICAL_IMAGE_INSTRUCTION, RECORD_ONLY_INSTRUCTION, SCOPE_VIEWPOINT_INSTRUCTION,
    UNCERTAIN_SOURCE_INSTRUCTION,
)
from research.flexible_scheduling.natural_frontier import discover, released, source_map
from scripts.continuing_crossworld_views import assert_snapshot
from scripts.continuing_native_joint_execution import evidence_claims, independent_observations, signature
from scripts.flexed_last_read_probe import probe_signature, run
from scripts.flexed_source_merge_sensitivity import CHOOSE, ROOT as PARENT, TASK

ROOT = Path("outputs/continuing/flexed-same-photo-dev06")
SOURCE = PARENT / "house-56-user-permits-alternative/joint"
OPEN_ROOT = ROOT.with_name("flexed-open-same-photo-dev07")
GROUNDED_ROOT = ROOT.with_name("flexed-open-grounded-same-photo-dev08")
SWITCH_ROOT = ROOT.with_name("flexed-explicit-source-uncertainty-dev09")


def configure(root, *, gated, grounded=False, allow_switch=False):
    receipt = SOURCE.with_suffix(".receipt.json")
    if signature(SOURCE) != read(receipt)["files"]:
        raise ValueError("The original condition and its photo are no longer sealed")
    judgement = next(row for row in read(PARENT/"chain-audit.json")["rows"]
                     if row["case"] == "house-56-user-permits-alternative" and row["method"] == "joint")
    chain, = judgement["chosen_source_chain"]
    if not chain["verified_whole_chain"] or chain["view"] != "left":
        raise ValueError("The archive does not support the earlier condition and left-source observation")
    robot = SOURCE/"private/robot"
    name = chain["photo"]
    rgb = robot/(name+".jpg")
    calls = read_trace_rows(robot/"model_calls.jsonl")[0]
    packet = calls[-1 if gated else 1]["input"]
    if (digest(rgb) != calls[1]["image_sha256"][0] or calls[1]["return_monotonic_seconds"] >=
            calls[-1]["dispatched_monotonic_seconds"] or packet["current_image_attached"] == gated):
        raise ValueError("The archived dispatch does not verify the left photo and parent timing")
    observed = []
    if gated:
        window, = [row for row in calls[1]["output"]["records"]
                   if (row["object_id"], row["evidence_image_id"], row["facts"]["visible"]) == ("窗户", name, True)]
        observed.append(window)

    task = TASK.format(first=CHOOSE, permission="可以")
    plan = discover(task)
    fields = ("椅子", "电视") if gated else ("椅子", "窗户")
    ready = {plan.fields[i].name for i in released(plan, {1: True} if gated else {}) if "left" in plan.fields[i].views}
    if ready != set(fields):
        raise ValueError("The controlled task does not license exactly the two readings on this image")
    scope = dict(open_for_reading=[dict(field=field,evidence_image_id=name) for field in fields],
                 allowed_final_pose=plan.finish, observed_facts=observed,
                 rule=RECORD_ONLY_INSTRUCTION+(HISTORICAL_IMAGE_INSTRUCTION if gated else ""))
    controlled = {key:packet[key] for key in ("current_image_id","geometry","scene_conditions",
                                             "recent_images","current_image_attached")}
    if not gated:
        controlled["recent_images"] = []
    controlled.update(authorized_task=task, records=observed, memory="", this_request_scope=scope)
    if grounded:
        original = read(OPEN_ROOT/"registration.json")
        prior = read(OPEN_ROOT/"summary.json")
        if prior["sends"] != 1 or prior["delivered"] or controlled != original["input"]:
            raise ValueError("The anchored intervention requires a sealed and otherwise identical failed request")
        anchor = read(robot/"onboard_0001.json")
        current = read(robot/(name+".json"))
        pose = source_map(plan, anchor, [current]).get(name)
        if pose != "left":
            raise ValueError("The anchored photograph differs from its authorized source")
        scope["rule"] += SCOPE_VIEWPOINT_INSTRUCTION
        scope["viewpoint_reference"] = dict(start_yaw_radians=anchor["yaw"], current_view=pose,
                                            evidence_views={name: pose})
    if allow_switch:
        if controlled != read(GROUNDED_ROOT/"registration.json")["input"]:
            raise ValueError("The explicit-uncertainty probe must retain the grounded input")
        from scripts.flexed_v6_terminal_replay import REPLACEMENT_SUFFIX
        controlled["authorized_task"] = task.replace(CHOOSE, CHOOSE+REPLACEMENT_SUFFIX)
        scope["may_switch_source_if_unresolved"] = [scope["open_for_reading"][0]]
        scope["rule"] += UNCERTAIN_SOURCE_INSTRUCTION
    meaning = ("A new matched same-image combination following an earlier real confirmed window. "
               "No previous chair or television decision is supplied. A single fixed-photo response is not a full task or a time estimate."
               if gated else
               "A new matched same-image combination for two independent open questions before the gate. "
               "No previous Boolean answer is supplied and television is out of scope.")
    registration = dict(
        input=controlled, scope=meaning,
        parent_receipt_sha256=digest(receipt), source_sha256=[digest(rgb)], name=name,
        prompt_sha256=sha256(upstream().SYSTEM.encode()).hexdigest(),
        model="gpt-6.1-terra", effort="max", maximum_sends=1,
    )
    if grounded:
        registration.update(
            scope="One controlled follow-up on the same failed initial pair. Only the verified viewpoint "
                  "reference and its interpretation instruction are added.",
            prior_failed_receipt_sha256=prior["receipt_sha256"],
        )
    if allow_switch:
        registration.update(
            scope="One real interface test for the explicitly authorized photo switch. "
                  "No alternative JPEG is sent or returned by this probe; test only the structured uncertainty marker.",
            grounded_receipt_sha256=read(GROUNDED_ROOT/"summary.json")["receipt_sha256"],
        )
    root.mkdir(exist_ok=True)
    assert_snapshot(root/"registration.json",registration)
    role = f"HISTORICAL onboard RGB {name}; observation memory only" if gated else (
        f"CURRENT onboard RGB {name}; current geometry belongs to this image")
    return registration, dict(label=role, data=rgb.read_bytes())


def grade(registration, episode):
    receipt_path = episode.with_suffix(".receipt.json")
    receipt = read(receipt_path)
    files = probe_signature(episode)
    if receipt["files"] and files != receipt["files"]:
        raise ValueError("The model receipt does not match the sealed files")
    elapsed = None
    correct, delivered = False, False
    if receipt["sends"] == 1:
        call, = read_trace_rows(episode/"model_calls.jsonl")[0]
        reservation, = read_trace_rows(episode/"sends.jsonl")[0]
        if (reservation["reservation"] != call["logical_job_attempt"] or reservation["reservation"] != 1
                or reservation["limit"] != registration["maximum_sends"]
                or reservation["image_sha256"] != call["image_sha256"]
                or reservation["model"] != call["model"]
                or reservation["reasoning_effort"] != call["reasoning_effort"]):
            raise ValueError("The model log and reservation do not match")
        if (call["model"] != registration["model"] or call["reasoning_effort"] != registration["effort"]
                or call["input"] != registration["input"] or call["image_sha256"] != registration["source_sha256"]
                or call["instructions_sha256"] != registration["prompt_sha256"]):
            raise ValueError("Actual model inputs differ from frozen calibration scope")
        output = call.get("output") or {}
        facts = list(evidence_claims(output.get("records") or []))
        expected = {(q["field"],q["evidence_image_id"])
                    for q in registration["input"]["this_request_scope"]["open_for_reading"]}
        delivered = (len(output.get("records") or []) == len(facts) == len(expected)
                     and {(f,p) for f,p,_ in facts} == expected)
        elapsed = call["return_monotonic_seconds"] - call["dispatched_monotonic_seconds"]
        case = next(c for c in read(PARENT/"registration.json")["cases"] if c["id"]=="house-56-user-permits-alternative")
        if delivered:
            with independent_observations(case, SOURCE) as assess:
                correct = all(assess(photo,field) is value for field,photo,value in facts)
    result = dict(sends=receipt["sends"], delivered=delivered, both_correct=correct, whole_task=False,
                  service_s=elapsed, wall_s=receipt["wall_s"], error=receipt["error"], receipt_sha256=digest(receipt_path))
    scope = registration["input"]["this_request_scope"]
    if "may_switch_source_if_unresolved" in scope:
        result["explicit_source_uncertainty"] = False
        result["window_correct"] = False
        if receipt["sends"] == 1:
            marker, = scope["may_switch_source_if_unresolved"]
            missing = output.get("unresolved_readings")
            result["explicit_source_uncertainty"] = (isinstance(missing, list) and missing == [marker]
                and not any(row.get("object_id") == marker["field"] for row in output.get("records", [])
                            if isinstance(row, dict)))
            window = next((row for row in facts if row[0] == "窗户"), None)
            if window and window[1] == registration["name"]:
                with independent_observations(case, SOURCE) as assess:
                    result["window_correct"] = assess(window[1],window[0]) is window[2]
    assert_snapshot(episode.parents[1]/"summary.json",result)
    assert_snapshot(episode.parents[1]/"raw-file-audit.json",dict(
        receipt_sha256=digest(receipt_path), files=files, contemporaneous=bool(receipt["files"])))
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status","run","grade"))
    parser.add_argument("--open", action="store_true", help="check the initial independent pair")
    parser.add_argument("--grounded", action="store_true", help="supply the verified reference for the failed open pair")
    parser.add_argument("--allow-switch", action="store_true", help="request explicit uncertainty after authorizing a source switch")
    args = parser.parse_args()
    if args.allow_switch and not (args.open and args.grounded):
        parser.error("--allow-switch requires --open --grounded")
    if args.grounded and not args.open:
        parser.error("--grounded requires --open")
    root = SWITCH_ROOT if args.allow_switch else GROUNDED_ROOT if args.grounded else OPEN_ROOT if args.open else ROOT
    episode = root / ("open-left" if args.open else "conditioned-left") / "read-two"
    registration, image = configure(root, gated=not args.open, grounded=args.grounded,
                                    allow_switch=args.allow_switch)
    if args.action == "status":
        print(dict(maximum_sends=1, sealed=episode.with_suffix(".receipt.json").is_file()))
    else:
        if args.action == "run":
            run(registration["input"], image, episode=episode)
        grade(registration, episode)


if __name__ == "__main__":
    main()
