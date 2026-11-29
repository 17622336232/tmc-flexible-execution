"""Measure where the native scheduler takes over first replies in development."""
import ast
from collections import Counter
from pathlib import Path

from experiments.flexible_execution.revision_audit import digest, read
from experiments.flexible_execution.timeline import read_trace_rows
from research.flexible_scheduling.native_continuation import proposal_plan
from research.flexible_scheduling.natural_frontier import discover
from scripts.continuing_crossworld_views import assert_snapshot


OUTPUT = Path("outputs/flexed-v6/mechanism/native-intake-coverage-dev01.json")
CONTINUING = Path("outputs/continuing")
CATALOG = Path("experiments/task_attack/tasks.py")
INDICATORS = {
    "object_identity": ("编号","货位","点位","车位"),
    "count_or_order": ("箱数","箱数量","订单"),
    "numeric_measurement": ("温度","摄氏度"),
    "physical_defect_or_access": ("裂纹","堵住","畅通","通行"),
    "open_area_coverage": ("这一排","眼前一排","每个","所有"),
    "explicit_view_anchor": ("原地","起始朝向"),
}


def regular_task_families():
    """Read the original 24 task constructors without evaluating private task inputs."""
    tree = ast.parse(CATALOG.read_text())
    task, = (node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="make_task")
    entries, = (node.value for node in task.body if isinstance(node,ast.Assign)
                and any(isinstance(target,ast.Name) and target.id=="requests" for target in node.targets))
    families = [ast.literal_eval(key) for key in entries.keys]
    if len(set(families))!=len(families):
        raise ValueError("Catalog has duplicate task families")
    return sorted(families)


def first_attempts():
    yield from sorted(Path("outputs/revision-study").glob("*/original-gpt/private/robot/model_calls.jsonl"))
    yield from sorted(CONTINUING.glob("*/*/original-gpt/private/robot/model_calls.jsonl"))
    for group in ("native-reply-continuation-dev03","native-reply-permission-dev04","native-resolved-scope-dev05"):
        yield from sorted((CONTINUING/group).glob("*/joint/private/robot/model_calls.jsonl"))


def row(path):
    calls, _ = read_trace_rows(path)
    candidates = [call for call in calls if call.get("dispatched_monotonic_seconds") is not None]
    if not candidates:
        return dict(path=str(path),outcome="no_dispatch")
    initial = candidates[0]
    inp = initial["input"]
    image = inp["current_image_id"]
    photo = path.parent/(image+".jpg")
    if (image!="onboard_0001" or inp.get("recent_images") or not photo.is_file()
            or initial["image_sha256"] != [digest(photo)]):
        return dict(path=str(path),outcome="no_matching_first_image")
    arm = path.parents[2].name
    result = initial.get("output")
    task = inp["authorized_task"]
    plan = discover(task)
    proposal = result.get("continuation_work") if isinstance(result,dict) else None
    proposed = False
    if proposal is not None:
        proposed = proposal_plan(task,result,{image:"front"}) is not None
    outcome = "direct" if plan else "proposed" if proposed else "fallback"
    receipt = path.parents[2].with_suffix(".receipt.json")
    fingerprint = digest(path)
    receipt_data = read(receipt) if receipt.is_file() else {}
    sealed_log = receipt_data.get("files",{}).get("private/robot/model_calls.jsonl")
    if sealed_log is not None and sealed_log != fingerprint:
        raise ValueError("Request log differs from its episode receipt")
    return dict(path=str(path),path_sha256=fingerprint,photo_sha256=initial["image_sha256"][0],
                study_arm=arm, outcome=outcome, log_covered_by_receipt=sealed_log is not None,
                direct_plan=plan is not None, proposal=proposed,
                proposed_in_reply=proposal is not None, recorded_reply=isinstance(result,dict),
                initial_action=(result.get("action") or {}).get("type") if isinstance(result,dict) else None,
                requested_capability_indicators=[name for name,terms in INDICATORS.items()
                                                 if any(term in task for term in terms)],
                task=task)


def main():
    rows = [row(source) for source in first_attempts()]
    selected = [d for d in rows if d.get("task")]
    arms = {arm:dict(Counter(d["outcome"] for d in selected if d["study_arm"]==arm))
            for arm in sorted({d["study_arm"] for d in selected})}
    ordinary = [d for d in selected if d["study_arm"]=="original-gpt"]
    unique_rejected = {d["task"]: d for d in ordinary if d["outcome"]=="fallback"}
    capability = Counter(indicator for d in unique_rejected.values() for indicator in d["requested_capability_indicators"])
    report = dict(regular_catalog_families=regular_task_families(), catalog_sha256=digest(CATALOG),
                  rows=rows, source_counts=arms, distinct_original_instructions=len({d["task"] for d in ordinary}),
                  different_rejected_original_instructions=len(unique_rejected),
                  capability_indicators_among_distinct_fallbacks=dict(capability), actual_sends=0,
                  scope="Exposed development first requests and scope proposals only. Indicators overlap and "
                        "do not prove necessity or authorization. No use of scoring truth or unseen outcomes.")
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    assert_snapshot(OUTPUT,report)
    print(dict(catalog_families=len(report["regular_catalog_families"]),eligible=len(selected),source_counts=arms,
               original_distinct=report["distinct_original_instructions"],
               fallback_indicators=dict(capability), actual_sends=0))


if __name__ == "__main__":
    main()
