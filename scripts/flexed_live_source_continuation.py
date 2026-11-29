"""Replay one real partial answer, then send just the native continuation."""
import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
from time import monotonic

from experiments.flexible_execution.continuing_jobs import unresolved_service_limits
from experiments.flexible_execution.request_budget import RequestBudget
from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import Timeline, read_trace_rows
from experiments.task_attack.model import ModelClient
from research.flexible_scheduling.native_joint_execution import run_joint
from research.flexible_scheduling.natural_frontier import discover, source_map
from scripts.continuing_crossworld_views import assert_snapshot
from scripts.continuing_native_joint_execution import evidence_claims, execute_public, independent_observations, signature
from scripts.continuing_room_event_calibration import launch_local
from scripts.flexed_same_photo_probe import SWITCH_ROOT
from scripts.flexed_source_merge_sensitivity import CHOOSE
from scripts.flexed_v6_terminal_replay import REPLACEMENT_SUFFIX, replacement_inputs

ROOT = Path("outputs/continuing/flexed-switch-continuation-dev10")
EPISODE = ROOT/"mixed"
RECEIPT = ROOT/"receipt.json"
DEADLINE = 150


def register():
    case, fixtures, references = replacement_inputs()
    case["instruction"] = case["instruction"].replace(CHOOSE, CHOOSE+REPLACEMENT_SUFFIX)
    partial = SWITCH_ROOT/"open-left/read-two"
    original, = read_trace_rows(partial/"model_calls.jsonl")[0]
    source_receipt = partial.with_suffix(".receipt.json")
    summary = read(SWITCH_ROOT/"summary.json")
    if (summary["receipt_sha256"] != digest(source_receipt) or
            read(source_receipt)["files"].get("model_calls.jsonl") != digest(partial/"model_calls.jsonl") or
            not summary["explicit_source_uncertainty"] or not summary["window_correct"] or
            original["image_sha256"] != [fixtures["left"]] or original["input"]["authorized_task"] != case["instruction"]):
        raise ValueError("A sealed real partial result for the same permission and image is required")
    registration = dict(
        case=case, source_receipt=digest(source_receipt), archive_references=references,
        prior_left_hash=fixtures["left"], maximum_sends=1, deadline_s=DEADLINE,
        resource_role="One partial reply replayed. Native simulator and one actual continuation; prices are an intervention.",
        code={str(path):digest(path) for path in (Path(__file__),
              Path("research/flexible_scheduling/native_joint_execution.py"),
              Path("research/flexible_scheduling/natural_frontier.py"),
              Path("research/flexible_scheduling/native_frontier_adapter.py"),
              Path("research/flexible_scheduling/cross_source_workflow.py"),
              Path("scripts/continuing_native_joint_execution.py"))},
    )
    ROOT.mkdir(exist_ok=True)
    assert_snapshot(ROOT/"registration.json", registration)
    return case, original


class ContinuationModel:
    def __init__(self, robot, archived):
        from uav_bridge.chatgpt_auth import CredentialStore
        self.client = ModelClient(robot/"model_calls.jsonl", timeout=120, effort="max",
            request_budget=RequestBudget(robot/"sends.jsonl",1),
            credential_store=CredentialStore(directory=Path("/home/tdszy/uav/Diff-VLA/.runtime/chatgpt")))
        self.robot = robot
        self.archived = archived
        self.replayed = 0

    def __getattr__(self, key):
        return getattr(self.client,key)

    @property
    def calls(self):
        return self.replayed+self.client.calls

    def request(self, prompt, packet, images=(), attempt_limit=1):
        self.client.deadline_monotonic = self.deadline_monotonic
        scope = packet["this_request_scope"]
        roster = scope["open_for_reading"]
        if not self.replayed:
            earlier = self.archived["input"]["this_request_scope"]
            if ([sha256(blob["data"]).hexdigest() for blob in images] != self.archived["image_sha256"] or
                    roster != earlier["open_for_reading"] or scope["observed_facts"] or
                    scope["viewpoint_reference"] != earlier["viewpoint_reference"] or
                    scope["may_switch_source_if_unresolved"] != earlier["may_switch_source_if_unresolved"]):
                raise ValueError("The simulator first scope differs from the sealed response support")
            self.replayed = 1
            reply = self.archived["output"]
            save(self.robot/"replayed_partial.json", dict(returned=monotonic(), roster=roster,
                 source=str(SWITCH_ROOT), reply=reply, dispatched_remotely=False))
            return reply
        views = scope["viewpoint_reference"]["evidence_views"]
        if ([(entry["field"],views.get(entry["evidence_image_id"])) for entry in roster] !=
                [("椅子", "front"), ("电视", "left")] or
                not any(name=="窗户" and source==roster[1]["evidence_image_id"] and value
                        for name,source,value in evidence_claims(scope["observed_facts"]))):
            raise ValueError("The next native request is outside the registered mixed continuation")
        return self.client.request(prompt,packet,images,attempt_limit=1)


def worker(case, original):
    def controller(backend, task, robot, event, timeout):
        model = ContinuationModel(robot, original)
        started = monotonic()
        try:
            return run_joint(backend, case["instruction"], robot, event, timeout, model=model,
                             trace=Timeline(robot/"timeline.jsonl"), mode="joint", prices=case["prices"])
        finally:
            save(EPISODE/"joint_terminal.json", dict(**backend.snapshot(), task_s=monotonic()-started,
                calls=model.client.calls, endpoint_block=getattr(model.external_error,"code",None)))
    execute_public(dict(deadline_s=DEADLINE),case,EPISODE,controller)


def grade(case):
    result = read(EPISODE/"result.json")
    terminal = read(EPISODE/"joint_terminal.json") if (EPISODE/"joint_terminal.json").is_file() else {}
    robot = EPISODE/"private/robot"
    events = read_trace_rows(robot/"timeline.jsonl")[0] if (robot/"timeline.jsonl").exists() else []
    calls = read_trace_rows(robot/"model_calls.jsonl")[0] if (robot/"model_calls.jsonl").exists() else []
    reservations = read_trace_rows(robot/"sends.jsonl")[0] if (robot/"sends.jsonl").exists() else []
    if len(calls) != len(reservations) or len(calls) != terminal.get("calls",0) or len(calls)>1:
        raise ValueError("Unexpected continuation request ledger")
    assert_snapshot(RECEIPT,dict(files=signature(EPISODE),endpoint_block=terminal.get("endpoint_block"),
                                calls=len(calls), registered=digest(ROOT/"registration.json")))
    report = result.get("report") or {}
    summary = dict(actual_sends=len(calls), replayed_partial=(robot/"replayed_partial.json").is_file(),
                   scoring_error=result.get("referee_error"), error=result.get("error"),
                   strict=False, service_s=None, natural_full_task=False)
    if calls:
        call, = calls
        if (reservations[0]["image_sha256"] != call["image_sha256"] or call["model"] != "gpt-6.1-terra"
                or call["reasoning_effort"] != "max" or call["logical_job_attempt"] != 1):
            raise ValueError("Model identity or attachment differs from its reservation")
        partial=read(robot/"replayed_partial.json")
        roster=call["input"]["this_request_scope"]["open_for_reading"]
        frames=[read(p) for p in sorted(robot.glob("onboard_*.json"))]
        plan=discover(case["instruction"])
        poses=source_map(plan,frames[0],[*frames,dict(image_id="final",position=terminal["position"],
                                                    yaw=terminal["yaw"])])
        origin = SWITCH_ROOT/"open-left/read-two"
        archived, = read_trace_rows(origin/"model_calls.jsonl")[0]
        origin_receipt = origin.with_suffix(".receipt.json")
        registered = read(ROOT/"registration.json")
        if (digest(origin_receipt) != registered["source_receipt"] or
                digest(origin/"model_calls.jsonl") != read(origin_receipt)["files"]["model_calls.jsonl"]
                or partial["reply"] != archived["output"] or partial["dispatched_remotely"]):
            raise ValueError("The replay does not reproduce the independently sealed partial answer")
        backed = set(evidence_claims(partial["reply"]["records"]))
        fresh = set(evidence_claims((call.get("output") or {}).get("records") or []))
        fresh_scope = {(q["field"],q["evidence_image_id"]) for q in roster}
        backed.update(claim for claim in fresh if claim[:2] in fresh_scope)
        claims = list(evidence_claims(report.get("records") or []))
        switches = [e for e in events if e["event"]=="joint_source_switched_after_uncertainty"]
        begin=call["dispatched_monotonic_seconds"]
        offers = [e for e in events if e["event"]=="joint_source_switch_candidates"]
        replacement = roster[0]["evidence_image_id"]
        earlier = next((e for e in events if e["event"]=="observation_finished"
                        and e.get("ok") and e["image_id"] == replacement),None)
        scope_ok= (len(switches)==len(offers)==1 and earlier is not None
                   and earlier["monotonic_seconds"] < offers[0]["monotonic_seconds"] < partial["returned"]
                   < switches[0]["monotonic_seconds"] < begin
                   and offers[0]["candidates"].get("椅子", {}).get(replacement) == digest(robot/(replacement+".jpg"))
                   and switches[0]["replacement_photo"]==replacement and {claim[:2] for claim in fresh} <= fresh_scope
                   and [(q["field"],poses.get(q["evidence_image_id"])) for q in roster] ==
                       [("椅子","front"),("电视","left")]
                   and [digest(robot/(image["image_id"]+".jpg")) for image in call["input"]["recent_images"]]
                       + ([digest(robot/(call["input"]["current_image_id"]+".jpg"))]
                          if call["input"]["current_image_attached"] else []) == call["image_sha256"])
        with independent_observations(case,EPISODE) as assess:
            correct = {name for name,image,value in claims if (name,image,value) in backed
                       and assess(image,name) is value}
        summary.update(strict=bool(scope_ok and report.get("outcome")=="accepted" and poses.get("final")==plan.finish
                                   and len(claims)==len(correct)==3),
                       service_s=call["return_monotonic_seconds"]-begin, scope_ok=scope_ok,
                       choices=roster, correct_fields=sorted(correct))
    assert_snapshot(ROOT/"summary.json",summary)
    print(summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("status","run","worker","grade"))
    args=parser.parse_args()
    if args.mode=="grade":
        grade(read(ROOT/"registration.json")["case"])
        return
    case,original=register()
    if args.mode=="status":
        print(dict(max_sends=1,sealed=RECEIPT.is_file(),started=EPISODE.exists()))
    elif args.mode=="worker":
        if not (ROOT/"start.json").is_file() or EPISODE.exists():
            raise SystemExit("The registered reservation is unavailable")
        worker(case,original)
    else:
        with (ROOT.parent/"online.lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (EPISODE/"result.json").is_file():
                if EPISODE.exists() or (ROOT/"start.json").exists() or unresolved_service_limits(ROOT.parent):
                    raise SystemExit("An unsettled attempt or existing service restriction prevents a new send")
                save(ROOT/"start.json",dict(registration=digest(ROOT/"registration.json")))
                process=launch_local(case["runtime"],case,Path(__file__).resolve(),["worker"],ROOT/"worker.log")
                if process.wait():
                    raise SystemExit("Preserved the original mixed continuation failure")
            grade(case)


if __name__=="__main__":
    main()
