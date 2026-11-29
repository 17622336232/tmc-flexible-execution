"""Send one already authorized terminal reading without also asking for a draft."""
import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
from time import monotonic

from experiments.flexible_execution.adapters.original_controller import upstream
from experiments.flexible_execution.continuing_jobs import unresolved_service_limits
from experiments.flexible_execution.request_budget import RequestBudget
from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import read_trace_rows
from experiments.task_attack.model import EXTERNAL_RESPONSE_CODES, ModelClient
from research.flexible_scheduling.native_joint_execution import (
    DRAFT_REPORT_INSTRUCTION, HISTORICAL_IMAGE_INSTRUCTION, RECORD_ONLY_INSTRUCTION,
)
from scripts.continuing_crossworld_views import assert_snapshot
from scripts.continuing_native_joint_execution import evidence_claims, independent_observations, signature


ROOT = Path("outputs/continuing/flexed-terminal-read-dev01")
PARENT = ROOT.parent/"flexed-signed-condition-dev03"
SOURCE = PARENT/"house-56-confirmed-absence/joint"
EPISODE = ROOT/"conditioned-window"/"reading-only"
RECEIPT = EPISODE.with_suffix(".receipt.json")


def configure():
    parent_receipt = SOURCE.with_suffix(".receipt.json")
    if read(parent_receipt)["files"] != signature(SOURCE):
        raise ValueError("The previous terminal attempt was not preserved")
    robot = SOURCE/"private/robot"
    original = read_trace_rows(robot/"model_calls.jsonl")[0][-1]
    row = next(r for r in read(PARENT/"summary-independent-v2.json")["rows"] if r["method"]=="joint")
    chain, = row["conditioned_evidence_reads"]
    packet = original["input"]
    scope = packet["this_request_scope"]
    field, = scope["open_for_reading"]
    photo = field["evidence_image_id"]
    if (chain["field"]!="窗户" or chain["image"]!=photo or chain["result_bound"]
            or not chain["shares_condition_image"] or chain["conditioned_on"][0]["value"] is not False
            or original["error"]["code"]!="timeout" or not scope["draft_report_if_ready"]
            or original["instructions_sha256"]!=sha256((upstream().SYSTEM+DRAFT_REPORT_INSTRUCTION).encode()).hexdigest()
            or original["image_sha256"]!=[digest(robot/(photo+".jpg"))]):
        raise ValueError("The previous request is outside the single protected scope")
    new_scope = {k:v for k,v in scope.items() if k not in ("draft_report_if_ready","complete_after_boolean_results")}
    new_scope["rule"] = RECORD_ONLY_INSTRUCTION
    if packet["current_image_attached"]:
        label = f"CURRENT onboard RGB {photo}; current geometry belongs to this image"
    else:
        new_scope["rule"] += HISTORICAL_IMAGE_INSTRUCTION
        label = f"HISTORICAL onboard RGB {photo}; observation memory only"
    new_input = {**packet,"this_request_scope":new_scope}
    ROOT.mkdir(exist_ok=True)
    assert_snapshot(ROOT/"registration.json",dict(parent_receipt=digest(parent_receipt),field=field,
        prompt_sha256=sha256(upstream().SYSTEM.encode()).hexdigest(),source_sha256=original["image_sha256"],
        model="gpt-6.1-terra",reasoning_effort="max",max_total_sends=1,timeout_s=120,input=new_input,
        role="Standalone matched photo and task history, with the draft instruction removed. Historical timeouts remain; a response cannot estimate causal speedup or full-task success."))
    return new_input, dict(label=label,data=(robot/(photo+".jpg")).read_bytes()), field


def probe_signature(episode):
    return {name: digest(episode/name) for name in ("sends.jsonl", "model_calls.jsonl")
            if (episode/name).is_file()}


def run(packet, image, *, episode=EPISODE, instructions=None):
    from uav_bridge.chatgpt_auth import CredentialStore
    parent = episode.parents[2]
    receipt = episode.with_suffix(".receipt.json")
    with (parent/"online.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():
            return
        if episode.exists() or unresolved_service_limits(parent):
            raise SystemExit("An unsettled attempt or service limit prevents another request")
        episode.mkdir(parents=True)
        budget = RequestBudget(episode/"sends.jsonl",1)
        client = ModelClient(episode/"model_calls.jsonl", timeout=120, effort="max", request_budget=budget,
            credential_store=CredentialStore(directory=Path("/home/tdszy/uav/Diff-VLA/.runtime/chatgpt")))
        started = monotonic()
        block = None
        error = None
        try:
            client.request(upstream().SYSTEM if instructions is None else instructions,packet,[image],attempt_limit=1)
        except Exception as ex:
            error = getattr(ex,"code",type(ex).__name__)
            if error in EXTERNAL_RESPONSE_CODES or getattr(ex,"status",None) in (401,403,429):
                block = error
        files = probe_signature(episode)
        save(receipt,dict(files=files,sends=client.calls,error=error,endpoint_block=block,wall_s=monotonic()-started))


def grade(field):
    receipt = read(RECEIPT)
    files = probe_signature(EPISODE)
    if receipt["files"] and files != receipt["files"]:
        raise ValueError("The single request receipt changed")
    log = EPISODE/"model_calls.jsonl"
    service = None
    correct = False
    action = None
    reg = read(ROOT/"registration.json")
    if receipt["sends"]==1:
        call, = read_trace_rows(log)[0]
        if (call["model"]!=reg["model"] or call["reasoning_effort"]!=reg["reasoning_effort"]
                or call["input"]!=reg["input"] or call["image_sha256"]!=reg["source_sha256"]
                or call["instructions_sha256"]!=reg["prompt_sha256"]):
            raise ValueError("The dispatched request differs from registration")
        service = call["return_monotonic_seconds"]-call["dispatched_monotonic_seconds"]
        output = call.get("output") or {}
        action = (output.get("action") or {}).get("type")
        claims = set(evidence_claims(output.get("records") or []))
        case, = read(PARENT/"registration.json")["cases"]
        with independent_observations(case,SOURCE) as assess:
            photo, name = field["evidence_image_id"], field["field"]
            correct = len(claims)==1 and (name,photo,assess(photo,name)) in claims
    result = dict(sends=receipt["sends"],strict_read_correct=correct,action=action,
                  service_s=service,wall_s=receipt["wall_s"],error=receipt["error"],whole_task=False,
                  source_report_sha256=digest(RECEIPT))
    assert_snapshot(ROOT/"summary.json",result)
    assert_snapshot(ROOT/"raw-file-audit.json",dict(
        receipt_sha256=digest(RECEIPT), files=files, contemporaneous=bool(receipt["files"])))
    print(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("status","run","grade"))
    action = parser.parse_args().action
    packet,image,field = configure()
    if action=="status":
        print(dict(max_sends=1,settled=RECEIPT.exists()))
    else:
        if action=="run":
            run(packet,image)
        grade(field)


if __name__=="__main__":
    main()
