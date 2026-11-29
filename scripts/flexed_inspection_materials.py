"""Measure shared-material offers and residual checks on ordinary recorded inspections."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import read_trace_rows
from experiments.task_attack.records import facts, object_id
from research.flexible_scheduling.evidence_dependencies import local_cut_bundles
from research.flexible_scheduling.native_object_scope import named_scope
from scripts.flexed_last_read_probe import probe_signature
from scripts.flexed_named_scope_probe import EPISODE, RECEIPT
from scripts.flexed_named_scope_replay import SOURCES, hydrate


def available_claims(call, camera):
    """Use actual supplied bytes and keep legacy claims separate from attestations."""
    packet, reply = call["input"], call["output"]
    supplied = [row["image_id"] for row in packet["recent_images"]] + [packet["current_image_id"]]
    photos = {image: digest(camera / (image + ".jpg")) for image in supplied}
    if list(photos.values()) != call["image_sha256"]:
        raise ValueError("A cited camera source differs from the dispatched bytes")
    declarations = reply.get("named_scope_sources") or []
    confirmed = {
        (entry["object_id"], entry["evidence_image_id"]) for entry in declarations
        if entry["field"] == "cracked"
    }
    rows = list(reply.get("records", []))
    if reply["action"]["type"] == "submit":
        rows += reply["report"]["records"]
    claims = set()
    for row in rows:
        image = row.get("evidence_image_id")
        value = facts(row).get("cracked")
        identity = object_id(row)
        if isinstance(identity, str) and type(value) is bool and image in photos:
            claims.add((identity, value, image, photos[image], (identity, image) in confirmed))
    return claims


def discover(claims):
    """Group identity/attribute observations by the source they actually require."""
    grouped = defaultdict(set)
    for identity, value, _, source, _ in claims:
        grouped[source].add((identity, value))
    return {source: frozenset(fields) for source, fields in grouped.items() if len({x[0] for x in fields}) > 1}


def choose(call, claims, *, enabled):
    """Test whether current evidence can justify ending without any new action."""
    started = perf_counter_ns()
    task = named_scope(call["input"]["authorized_task"])
    offers = discover(claims) if enabled else {}
    supports = defaultdict(set)
    values = defaultdict(set)
    for identity, value, _, source, declared in claims:
        if declared:
            supports[identity].add(source)
            values[identity].add(value)
    pending = sorted(key for key in task[0] if len(values[key]) != 1) if task else None
    have_full_named_scope = bool(task and not pending)
    action = call["output"]["action"]["type"]
    # This shadow check can retain a native terminal action. It never replaces
    # an open coverage or navigation decision with a claim about unseen scope.
    checks = dict(action=action, named_scope_complete=have_full_named_scope,
                  named_fields_unresolved=pending, open_or_unsupported_scope=task is None,
                  requested_new_actions=0, removed_actions=0, removed_calls=0)
    result = dict(**checks, shared_sources={source: sorted(fields) for source, fields in sorted(offers.items())},
                  work_ns=perf_counter_ns() - started)
    if have_full_named_scope:
        obligations = tuple(tuple({source} for source in supports[key]) for key in task[0])
        generic = local_cut_bundles((obligations,), held={p for names in supports.values() for p in names}, outside=(), local=())
        result["generic_needs_additional_material"] = (frozenset() not in generic)
    return result


def compare(name, call, image_root, source_fingerprint):
    claims = available_claims(call, image_root)
    off = choose(call, claims, enabled=False)
    on = choose(call, claims, enabled=True)
    current = call["input"]["current_image_id"]
    return dict(case=name, current_image=current, source_receipt_or_log=source_fingerprint,
                initial_action=call["output"]["action"]["type"],
                evidenced_now=sorted(id for id, _, img, _, _ in claims if img == current),
                other_image_claims=sorted(id for id, _, img, _, _ in claims if img != current),
                attestations=sorted(id for id, _, _, _, attested in claims if attested),
                off=off, on=on)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, default=1)
    args = parser.parse_args()
    output = Path(f"outputs/flexed-v6/mechanism/inspection-materials-dev{args.revision:02d}")
    registration = read(RECEIPT)
    if registration["sends"] != 1 or registration["files"] != probe_signature(EPISODE):
        raise ValueError("The real finite inspection input is no longer sealed")
    closed, = read_trace_rows(EPISODE / "model_calls.jsonl")[0]
    _, _, frames, _ = hydrate("cracks-prim")
    output.mkdir()
    files = output / "finite-source"
    files.mkdir()
    (files / (closed["input"]["current_image_id"] + ".jpg")).write_bytes(frames[0]["data"])
    rows = [compare("complete-named", closed, files, digest(RECEIPT))]

    for label, source in (("partial-open-row", "cracks-prim"), ("mixed-evidence-quality", "split-photos")):
        archived, _, _, _ = hydrate(source)
        episode, _, log, _ = SOURCES[source]
        camera = Path("outputs") / episode / "original-gpt/private/robot"
        rows.append(compare(label, archived, camera, log))
    complete, partial, uncertain = rows
    if (not complete["on"]["named_scope_complete"] or complete["initial_action"] != "submit"
            or len(complete["on"]["shared_sources"]) != 1
            or not partial["on"]["open_or_unsupported_scope"] or partial["initial_action"] != "move"
            or len(partial["on"]["shared_sources"]) != 1
            or uncertain["on"]["shared_sources"] or len(uncertain["evidenced_now"]) != 1
            or len(uncertain["other_image_claims"]) != 1):
        raise ValueError("The three archived observations no longer support the prescribed contrasts")
    result = dict(cases=rows, actual_sends=0, actual_cancelled_calls=0, actual_cancelled_actions=0,
                  scope="Shadow discovery check at real model decisions. Open or unsupported scope stays unresolved. "
                        "A terminal report does not prove an open row is covered. Runtime cost is discovery only, "
                        "with file and SHA validation shared, and no matched new whole episode.")
    save(output / "summary.json", result)
    print([(row["case"], row["initial_action"], len(row["on"]["shared_sources"]),
            row["on"]["open_or_unsupported_scope"]) for row in rows])


if __name__ == "__main__":
    main()
