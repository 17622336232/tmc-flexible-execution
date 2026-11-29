"""Exercise terminal staging through a live simulator with hash-matched archived facts.

No real model endpoint is used. The transport fixture releases two previously
returned Boolean findings only from their exact original JPEGs. The motion,
RGB capture, native loop and postsession referee run anew in each arm.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from threading import Event
from time import monotonic

from experiments.flexible_execution.adapters.native_room import NativeRoomBackend
from experiments.flexible_execution.public_visual import _house, open_controller
from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import Timeline, read_trace_rows
from experiments.task_attack.runtime import append_json
from research.flexible_scheduling.native_joint_execution import run_joint
from research.flexible_scheduling.natural_frontier import discover, released, source_map
from scripts.continuing_native_joint_execution import (
    evidence_claims, independent_observations, signature,
)
from scripts.continuing_room_event_calibration import launch_local


ROOT = Path("outputs/flexed-v6/mechanism/terminal-replay-dev01")
LIVE = Path("outputs/continuing/flexed-terminal-continuation-dev01")
CONDITION = "如果侧面有窗户，再检查侧面照片里有没有绿植。"
MODES = ("separate-report", "staged-report", "staged-unknown")
DEPARTURE_MODES = ("held-return-off", "held-return-on", "held-return-prohibited")
LOCAL_MODES = ("local-report-off", "local-report-on", "local-report-unknown")
SERIAL_MODES = ("read-front-first", "read-gate-first", "deny-early-capture")
SIGNED_MODES = ("confirmed-present", "confirmed-absent")
REPLACEMENT_MODES = ("replacement-authorized", "replacement-allowed-retain", "replacement-not-authorized")
REPLACEMENT_SUFFIX = "，若这张照片无法判定，可以改用另一处的实拍照片"
SOURCE = Path(__file__).resolve()


class MeasuredRoom(NativeRoomBackend):
    def __init__(self, simulator):
        super().__init__(simulator)
        self.side_exposed = Event()
        self.front_arrived = Event()
        self.measured_returns = []

    def observe(self):
        frame, pose = super().observe()
        if abs(pose["yaw"]-self.anchor["yaw"]) > .2:
            self.side_exposed.set()
        return frame, pose

    def move(self, target):
        pose = super().move(target)
        if self.side_exposed.is_set() and abs(pose["yaw"]-self.anchor["yaw"]) < .02:
            self.measured_returns.append(dict(at=monotonic(), pose=pose))
            self.front_arrived.set()
        return pose


class SealedFindings:
    deadline_monotonic = float("inf")

    def __init__(self, room, fields, log, mode):
        self.room = room
        self.calls = 0
        self.wall_seconds = 0
        self.fields = fields
        self.log = log
        self.mode = mode
        self.withheld_once = False

    def request(self, prompt, context, images=(), attempt_limit=1):
        self.calls += 1
        started = monotonic()
        scope = context["this_request_scope"]
        asks = scope["open_for_reading"]
        if len(asks) > 1:
            raise ValueError("Replay does not support a new combined model input")
        output = dict(action=dict(type="record"), records=[])
        if asks:
            ask, = asks
            name, photo = ask["field"], ask["evidence_image_id"]
            expected, value = self.fields[name]
            if [sha256(v["data"]).hexdigest() for v in images] != [expected]:
                raise ValueError(f"OUT_OF_SUPPORT: pixels for {name} differ from the sealed source")
            sync = (self.room.front_arrived if name == "窗户" or self.mode == "held-return-on"
                    else self.room.side_exposed)
            if not (name == "椅子" and self.mode == "held-return-prohibited") and not sync.wait(10):
                raise ValueError("Expected simulator milestone did not occur during the controlled request")
            if name == "窗户" and self.mode in ("staged-unknown", "local-report-unknown") and not self.withheld_once:
                self.withheld_once = True
            else:
                output["records"] = [dict(object_id=name, evidence_image_id=photo, facts=dict(visible=value))]
        report = dict(outcome="accepted", records=scope["observed_facts"] + output["records"],
                      summary="Controlled transport fixture")
        if not asks or (self.mode not in LOCAL_MODES and scope.get("complete_after_boolean_results")):
            output.update(action=dict(type="submit"), report=report)
        elif self.mode not in LOCAL_MODES and scope.get("draft_report_if_ready"):
            # Even a premature draft must be withheld if its reading is absent.
            output["provisional_report"] = report
        ended = monotonic()
        self.wall_seconds += ended-started
        append_json(self.log, dict(fields=asks, elapsed_s=ended-started, returned=ended, draft=(
            "provisional_report" in output), returned_findings=output["records"]))
        return output


class SealedConditionalFindings(SealedFindings):
    def request(self, prompt, context, images=(), attempt_limit=1):
        self.calls += 1
        started = monotonic()
        scope = context["this_request_scope"]
        asks = scope["open_for_reading"]
        names = [entry["image_id"] for entry in context["recent_images"]]
        if context["current_image_attached"]:
            names.append(context["current_image_id"])
        sent = {name: sha256(view["data"]).hexdigest() for name, view in zip(names, images)}
        if set(sent) != {q["evidence_image_id"] for q in asks}:
            raise ValueError("Unexpected photo in the controlled request")
        plan = discover(context["authorized_task"])
        facts = {r["object_id"]:r["facts"]["visible"] for r in scope["observed_facts"]}
        prior = {i:facts[f.name] for i,f in enumerate(plan.fields) if f.name in facts}
        if not {q["field"] for q in asks} <= {plan.fields[i].name for i in released(plan,prior)}:
            raise ValueError("The dependent field was issued before the actual gate reply")
        if self.mode == "read-front-first" and self.calls == 1:
            if not self.room.side_exposed.wait(10):
                raise ValueError("The baseline did not reach the admitted side while A was pending")
        records = []
        for ask in asks:
            field, image = ask["field"], ask["evidence_image_id"]
            expected, value = self.fields[field]
            if sent[image] != expected:
                raise ValueError(f"OUT_OF_SUPPORT: pixels for {field} differ from the sealed source")
            records.append(dict(object_id=field, evidence_image_id=image, facts=dict(visible=value)))
        ended = monotonic()
        self.wall_seconds += ended-started
        append_json(self.log, dict(fields=asks, elapsed_s=ended-started, returned=ended,
                                   returned_findings=records, attached=sent))
        return dict(action=dict(type="record"), records=records)


class PartialSourceFixtures(SealedFindings):
    def request(self, prompt, context, images=(), attempt_limit=1):
        started = monotonic()
        self.calls += 1
        scope = context["this_request_scope"]
        asks = scope["open_for_reading"]
        ids = [item["image_id"] for item in context["recent_images"]]
        if context["current_image_attached"]:
            ids.append(context["current_image_id"])
        hashes = {name: sha256(blob["data"]).hexdigest() for name,blob in zip(ids, images)}
        if set(hashes) != {entry["evidence_image_id"] for entry in asks}:
            raise ValueError("Unexpected image in replayed scope")
        known = {name: (source, value) for name, source, value in evidence_claims(scope["observed_facts"])}
        findings, unavailable = [], []
        for ask in asks:
            name, photo = ask["field"], ask["evidence_image_id"]
            if name == "电视" and known.get("窗户") != (photo, True):
                raise ValueError("The fixture was asked for television before its gate returned")
            if self.calls == 1 and name == "椅子":
                if hashes[photo] != self.fields["left"]:
                    raise ValueError("The unknown finding was tied to a specific original photo")
                unavailable.append(ask)
                continue
            original = self.fields["findings"].get((name, hashes[photo]))
            if original is None:
                raise ValueError("Fixture question differs from its original image and reply")
            findings.append(dict(object_id=name, evidence_image_id=photo, facts=dict(visible=original)))
        ended = monotonic()
        append_json(self.log, dict(fields=asks, attached=hashes, returned_findings=findings,
                                   unresolved=unavailable, dispatched=started, returned=ended))
        return dict(action=dict(type="record"), records=findings, unresolved_readings=unavailable)


def replacement_inputs():
    from scripts.flexed_same_photo_probe import GROUNDED_ROOT, ROOT as prior
    from scripts.flexed_source_merge_sensitivity import CHOOSE, ROOT as parent, TASK

    reference = parent/"house-56-user-permits-alternative/joint"
    receipt = reference.with_suffix(".receipt.json")
    if signature(reference) != read(receipt)["files"]:
        raise ValueError("The original complete task differs from its receipt")
    full = read_trace_rows(reference/"private/robot/model_calls.jsonl")[0]
    left = full[1]["image_sha256"][0]
    sources, findings = {"full_task":digest(receipt)}, {}
    for call in full:
        photo_hash, = call["image_sha256"]
        for name, _, value in evidence_claims(call["output"].get("records") or ()):
            findings[name, photo_hash] = value

    for label, root, folder in (("partial", GROUNDED_ROOT, "open-left"), ("later", prior, "conditioned-left")):
        signed = read(root/"raw-file-audit.json")
        log = root/folder/"read-two/model_calls.jsonl"
        if digest(log) != signed["files"]["model_calls.jsonl"]:
            raise ValueError("The fixed-photo diagnostic differs from its post-run audit")
        call, = read_trace_rows(log)[0]
        if call["image_sha256"] != [left]:
            raise ValueError("The fixture observations must bind the same archived image")
        rows = {name: value for name, _, value in evidence_claims(call["output"].get("records") or ())}
        if label == "partial":
            if rows != {"窗户": True} or "不能可靠判断" not in call["output"]["reason"]:
                raise ValueError("No observed uncertainty on this particular chair photo")
        else:
            if not read(root/"summary.json")["both_correct"] or set(rows) != {"椅子", "电视"}:
                raise ValueError("The candidate fallback lacks independently correct later facts")
            findings.update({(name,left): value for name,value in rows.items()})
        sources[label] = digest(log)
    case = next(c for c in read(parent/"registration.json")["cases"] if c["id"]=="house-56-user-permits-alternative")
    task = TASK.format(first=CHOOSE, permission="可以")
    prices = dict(travel_s=[[0,.95],[.62,0]], photo_s=.12, single_s=10, same_s=6,
                  cross_s=4, cross_enabled=True, calibrated_return=True, local_terminal_report=True,
                  scoped_service_history=[dict(
                      fields=[dict(name="椅子",view="front"),dict(name="窗户",view="left")],
                      observations=[dict(seconds=70,delivered=True)]*2,
                  )])
    return {**case,"instruction":task,"prices":prices}, dict(left=left, findings=findings), sources


def conditional_inputs(case, fields):
    from scripts.flexed_conditional_pair_assay import ROOT as assay

    # Use the late single response for the narrowed field. The OLD task's broader
    # plant read cannot supply this fact.
    seals = read(assay/"sealed.json")
    scores = {row["mode"]:row for row in read(assay/"summary.json")["rows"] if row["block"]=="56-repeat-2"}
    originals = {}
    for mode in ("side", "joint"):
        slot = assay/("01-"+mode)
        path, receipt = slot/"model_calls.jsonl", slot/"receipt.json"
        if seals[slot.name] != dict(receipt=digest(receipt), call=digest(path)) or not scores[mode]["correct"]:
            raise ValueError("The standalone narrow-category response did not pass independent grading")
        original, = read_trace_rows(path)[0]
        originals[mode] = original
    call, combined = (originals[k] for k in ("side", "joint"))
    (source,) = call["image_sha256"]
    expected_combined = dict(front="positive" if fields["椅子"][1] else "negative",
                             side=call["output"]["side"])
    if (source != fields["窗户"][0] or call["output"]["side"] not in ("positive", "negative")
            or combined["image_sha256"] != [fields["椅子"][0],source]
            or combined["output"] != expected_combined):
        raise ValueError("The independent single and merged replies do not bind the same field values and images")
    original, = read(LIVE/"registration.json")["cases"]
    task = original["instruction"].replace("绿植", "室内盆栽")
    return ({**case, "instruction":task,
             "score_predicates":{**case["score_predicates"], "室内盆栽":"HousePlant"}},
            {**fields, "室内盆栽":(source, call["output"]["side"]=="positive")},
            {k:seals["01-"+k]["call"] for k in originals})


def signed_task(case, mode):
    instruction = case["instruction"]
    if mode == "confirmed-present":
        clause, unused = "侧面没有窗户", "门"
    else:
        instruction = (instruction.replace("也看看侧面照片里有没有窗户", "也看看侧面照片里有没有室内盆栽")
                       .replace("如果侧面有窗户，再检查侧面照片里有没有室内盆栽",
                                "如果侧面没有室内盆栽，再检查侧面照片里有没有窗户"))
        clause, unused = "侧面有室内盆栽", "门"
    instruction = instruction.replace("最后恢复起始朝向",
        f"如果{clause}，再检查侧面照片里有没有{unused}。最后恢复起始朝向")
    return {**case, "instruction":instruction, "score_predicates":{**case["score_predicates"], unused:"Door"}}


def archived_chair_window(fields):
    folder = Path("outputs/continuing/native-order-branches-dev07/house-56-collect-first/joint")
    receipt = folder.with_suffix(".receipt.json")
    if read(receipt)["files"] != signature(folder):
        raise ValueError("The previously accepted native merged task changed")
    log = folder/"private/robot/model_calls.jsonl"
    call, = read_trace_rows(log)[0]
    findings = {name:value for name,_,value in evidence_claims(call["output"]["records"])}
    if (call["image_sha256"] != [fields[name][0] for name in ("椅子","窗户")]
            or findings != {name:fields[name][1] for name in ("椅子","窗户")}):
        raise ValueError("The negative-branch merge lacks the same seated evidence")
    return digest(log)


def conditional_prices(prices, mode):
    # Intervention-only prices. Neither favorable realized assay time is copied
    # into a natural online treatment. Both arms have access to all legal pairs.
    groups = []
    if mode in SIGNED_MODES:
        gate, opened = ("窗户","室内盆栽") if mode == "confirmed-present" else ("室内盆栽","窗户")
        observations = ((gate,60), (opened,4), ("门",4))
    else:
        observations = (("窗户",60), ("室内盆栽",4 if mode != "read-front-first" else 60))
    for second, price in observations:
        groups.append(dict(fields=[dict(name="椅子",view="front"),dict(name=second,view="side")],
            observations=[dict(seconds=price, delivered=True, independently_correct=True) for _ in range(2)]))
    return {**prices,"cross_enabled":True,"cross_s":24,"single_s":12,"same_s":18,
            "local_terminal_report":True,"scoped_service_history":groups}


def inputs():
    registration = read(LIVE/"registration.json")
    case, = registration["cases"]
    reference = LIVE/case["id"]/"joint-retain-report-turn"
    receipt = reference.with_suffix(".receipt.json")
    if signature(reference) != read(receipt)["files"]:
        raise ValueError("Sealed source episode changed")
    fields = {}
    for call in read_trace_rows(reference/"private/robot/model_calls.jsonl")[0]:
        output = call.get("output") or {}
        for name, photo, value in evidence_claims(output.get("records") or []):
            if name not in ("椅子", "窗户"):
                continue
            source = digest(reference/"private/robot"/(photo+".jpg"))
            if call["image_sha256"] != [source]:
                raise ValueError("Original field was not bound to a single known archived JPEG")
            fields[name] = (source, value)
    if set(fields) != {"椅子", "窗户"} or CONDITION not in case["instruction"]:
        raise ValueError("The registered contrast is outside archived support")
    task = case["instruction"].replace(CONDITION, "")
    prices = {k: v for k, v in case["prices"].items() if k != "request_history"}
    targets = {k: case["score_predicates"][k] for k in fields}
    return {**case, "instruction": task, "score_predicates": targets,
            "prices": {**prices, "cross_enabled": False}}, fields, digest(receipt)


def worker(case, fields, mode):
    ep = ROOT/mode
    robot = ep/"private/robot"
    robot.mkdir(parents=True)
    runtime = case["runtime"]
    house, world = _house(Path(runtime["archive"]), case["house"])
    if world != case["world"]:
        raise ValueError("The controlled exercise changed the official room")
    simulator = open_controller(house, Path(runtime["build_dir"]), "opengl", os.environ["DISPLAY"],
                                segmentation=True)
    room = MeasuredRoom(simulator)
    trace = Timeline(robot/"timeline.jsonl")
    fixture_type = (PartialSourceFixtures if mode in REPLACEMENT_MODES else
                    SealedConditionalFindings if mode in SERIAL_MODES+SIGNED_MODES else SealedFindings)
    fixture = fixture_type(room, fields, robot/"replay_calls.jsonl", mode)
    prices = {**case["prices"], "terminal_rewrite": mode != "separate-report",
              "held_departure": mode in ("held-return-on", "held-return-prohibited"),
              "local_terminal_report": mode in LOCAL_MODES[1:]+REPLACEMENT_MODES}
    if mode in SERIAL_MODES+SIGNED_MODES:
        prices = conditional_prices(prices, mode)
    if mode == "replacement-allowed-retain":
        prices["cross_s"] = 60
    try:
        report, stats = run_joint(room, case["instruction"], robot, lambda *args, **kwargs: None,
            60, model=fixture, trace=trace, mode="joint", retain_pending_photo=True, prices=prices)
        final = room.snapshot()
        save(ep/"observed.json", dict(report=report, final=final, stats=stats, new_requests=0,
                                      measured_returns=room.measured_returns))
        room.archive_scoring(ep, case["score_predicates"])
    finally:
        simulator.stop()


def grade(case, mode):
    ep = ROOT/mode
    robot = ep/"private/robot"
    observed = read(ep/"observed.json")
    plan = discover(case["instruction"])
    frames = [read(p) for p in sorted(robot.glob("onboard_*.json"))]
    poses = source_map(plan, frames[0], [*frames, dict(image_id="final", **observed["final"])])
    findings = list(evidence_claims(observed["report"]["records"]))
    events = read_trace_rows(robot/"timeline.jsonl")[0]
    calls = read_trace_rows(robot/"replay_calls.jsonl")[0]
    archived = {(r["object_id"], r["evidence_image_id"], r["facts"]["visible"])
                for call in calls for r in call["returned_findings"]}
    with independent_observations(case, ep) as assess:
        correct = {name for name, image, value in findings
                   if (name, image, value) in archived and assess(image, name) is value
                   and any(f.name == name and poses[image] in f.views for f in plan.fields)}
    expected_count = len(plan.fields)
    if mode in SIGNED_MODES:
        past = {}
        identities = {field.name:i for i,field in enumerate(plan.fields)}
        for call in calls:
            allowed = released(plan, past)
            if any(identities[q["field"]] not in allowed for q in call["fields"]):
                raise AssertionError("A signed branch was read without a prior released observation")
            past.update({identities[q["object_id"]]:q["facts"]["visible"] for q in call["returned_findings"]})
        if released(plan, past) or "门" in {name for name,_,_ in findings} or len(past) != 3:
            raise AssertionError("Unresolved signed branch or unpermitted report finding")
        expected_count = len(past)
    strict = (observed["report"]["outcome"] == "accepted" and poses.get("final") == plan.finish
              and len(findings) == len(correct) == expected_count)
    commits = [v for v in events if v["event"] == "joint_terminal_rewrite_committed"]
    submits = [v for v in events if v["event"] == "report_written"]
    if not strict or len(submits) != 1 or (commits and commits[0]["monotonic_seconds"] > submits[0]["monotonic_seconds"]):
        raise AssertionError(f"Controlled simulator acceptance failed: {mode}")
    departures = [v for v in events if v["event"] == "joint_held_departure_finished"]
    adopted = []
    for v in departures:
        captured = read(robot/(v["image_id"]+".json"))
        if captured["sha256"] != digest(robot/(v["image_id"]+".jpg")) or not v["measured_feedback"]["ok"]:
            raise ValueError("The archived physical departure does not bind to its observation")
        roots = [c["returned"] for c in calls if c["fields"] and c["fields"][0]["field"] == "椅子"]
        started = next(e for e in events if e["event"] == "joint_held_departure_started")
        physical = [e for e in observed["measured_returns"]
                    if started["monotonic_seconds"] <= e["at"] <= v["monotonic_seconds"]]
        if (len(physical) != 1 or not captured["ros_stamp"] < started["monotonic_seconds"]
                or not physical[0]["at"] <= min(roots)
                or physical[0]["pose"] != observed["final"]):
            raise ValueError("The actual shutter and completed movement did not precede the first return")
        if any(image == v["image_id"] for _, image, _ in findings):
            adopted.append(v["image_id"])
    sequence_proof = {}
    if mode in SERIAL_MODES+SIGNED_MODES:
        by_field = {q["field"]:(q["evidence_image_id"], call)
                    for call in calls for q in call["fields"]}
        c_name,b_name = ("窗户","室内盆栽") if mode == "confirmed-absent" else ("室内盆栽","窗户")
        dependent, c = by_field[c_name]
        gate, b = by_field[b_name]
        first_turn = next(v for v in events if v["event"] == "action_started" and v["action"] == "move")
        a = by_field["椅子"][1]
        sequence_proof = dict(gate_image=gate, dependent_image=dependent,
            same_source_id=gate==dependent, gate_return_before_dependent_send=b["returned"] < c["returned"]-c["elapsed_s"],
            physical_turn_before_front_reply=first_turn["monotonic_seconds"] < a["returned"])
        if (not sequence_proof["same_source_id"] or not sequence_proof["gate_return_before_dependent_send"]
                or sequence_proof["physical_turn_before_front_reply"] != (mode != "deny-early-capture")):
            raise AssertionError(f"Controlled permission and observation chain failed: {mode}")
    if mode in REPLACEMENT_MODES:
        first, second = calls
        switches = [e for e in events if e["event"] == "joint_source_switched_after_uncertainty"]
        assignment = [{item["field"]:item["evidence_image_id"] for item in c["fields"]} for c in calls]
        wanted = mode == "replacement-authorized"
        chair_sources = [poses[entry["椅子"]] for entry in assignment]
        window = assignment[0]["窗户"]
        if (first["returned"] >= second["dispatched"] or
                window != assignment[1]["电视"] or
                chair_sources != ["left", "front" if wanted else "left"] or
                len(switches) != int(wanted) or
                ("椅子", assignment[1]["椅子"]) not in {row[:2] for row in findings}):
            raise AssertionError("Controlled uncertainty and source replacement did not reach delivery")
        offers = [e for e in events if e["event"] == "joint_source_switch_candidates"]
        permitted = mode != "replacement-not-authorized"
        if permitted:
            offer = next(e for e in offers if e["request_attempt"] == 1)
            photo = assignment[1]["椅子"] if wanted else frames[0]["image_id"]
            earlier = next(e for e in events if e["event"] == "observation_finished" and e["image_id"] == photo)
            if (not earlier["monotonic_seconds"] < offer["monotonic_seconds"] < first["dispatched"]
                    or offer["request_attempt"] != 1
                    or offer["candidates"].get("椅子", {}).get(photo) != digest(robot/(photo+".jpg"))):
                raise AssertionError("The replacement is absent from the pre-dispatch physical source record")
        elif offers:
            raise AssertionError("Switch candidates were proposed without user authorization")
        sequence_proof = dict(chair_source_views=chair_sources, switched_after_unknown=wanted,
                              pre_dispatch_source_record_verified=permitted,
                              gate_source=window, dependent_source=assignment[1]["电视"])
    return dict(mode=mode, strict=strict, fixture_calls=len(calls), early_departures=len(departures),
                adopted_departure_sources=adopted, measured_returns=observed.get("measured_returns", []),
                report_only=sum(not v["fields"] for v in calls), commits=len(commits),
                local_reports=sum(v["event"] == "joint_local_report" for v in events),
                requested=[v["fields"] for v in calls], positions=poses, new_requests=0, **sequence_proof)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=MODES+DEPARTURE_MODES+LOCAL_MODES+SERIAL_MODES+SIGNED_MODES+REPLACEMENT_MODES)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--departure", action="store_true")
    variants.add_argument("--local-closure", action="store_true")
    variants.add_argument("--conditional-sequence", action="store_true")
    variants.add_argument("--signed-condition", action="store_true")
    variants.add_argument("--replace-uncertain-source", action="store_true")
    arg = parser.parse_args()
    case, fields, source = replacement_inputs() if arg.replace_uncertain_source else inputs()
    global ROOT
    modes = DEPARTURE_MODES if arg.departure else LOCAL_MODES if arg.local_closure else MODES
    if arg.departure:
        ROOT = ROOT.with_name("held-return-replay-dev02")
        prior = read(Path("outputs/continuing/native-service-history-dev01.json"))["samples"]
        case["prices"]["request_history"] = prior
    if arg.local_closure:
        ROOT = ROOT.with_name("terminal-local-closure-dev02")
    conditional_source = None
    if arg.conditional_sequence or arg.signed_condition:
        ROOT = ROOT.with_name("signed-condition-replay-dev01" if arg.signed_condition else "conditional-sequence-replay-dev02")
        modes = SIGNED_MODES if arg.signed_condition else SERIAL_MODES
        case, fields, conditional_source = conditional_inputs(case, fields)
        if arg.signed_condition:
            conditional_source["chair_window_native_merged"] = archived_chair_window(fields)
    if arg.replace_uncertain_source:
        ROOT = ROOT.with_name("uncertain-source-replay-dev04")
        modes = REPLACEMENT_MODES

    def task_for(mode):
        if mode in REPLACEMENT_MODES[:2]:
            from scripts.flexed_source_merge_sensitivity import CHOOSE
            return {**case,"instruction":case["instruction"].replace(CHOOSE, CHOOSE+REPLACEMENT_SUFFIX)}
        if mode in SIGNED_MODES:
            return signed_task(case, mode)
        if mode in ("held-return-prohibited", "deny-early-capture"):
            return {**case, "instruction": case["instruction"].replace(
                "可以在等待时提前拍摄侧面照片", "不允许提前拍摄侧面照片")}
        return case

    if arg.worker:
        worker(task_for(arg.worker), fields, arg.worker)
        return
    ROOT.mkdir(parents=True, exist_ok=False)
    save(ROOT/"registration.json", dict(source_receipt=source,
                                        instructions={m: task_for(m)["instruction"] for m in modes},
                                        script_sha256=digest(SOURCE), modes=modes,
                                        pipeline_sha256={str(p):digest(p) for p in (
                                            Path("research/flexible_scheduling/native_joint_execution.py"),
                                            Path("research/flexible_scheduling/cross_source_workflow.py"),
                                            Path("research/flexible_scheduling/event_policy.py"),
                                            Path("research/flexible_scheduling/event_workflow.py"),
                                            Path("research/flexible_scheduling/natural_frontier.py"),
                                            Path("research/flexible_scheduling/native_frontier_adapter.py"),
                                            Path("research/flexible_scheduling/native_condition_resolution.py"),
                                            Path("experiments/task_attack/agent.py"))},
                                        evidence_sha256=(dict(left=fields["left"], findings=[
                                            [name, image, value] for (name,image),value in fields["findings"].items()
                                        ]) if arg.replace_uncertain_source else fields), real_model_sends=0,
                                        conditional_service_reply_sha256=conditional_source,
                                        price_intervention=bool(arg.conditional_sequence or arg.signed_condition or arg.replace_uncertain_source)))
    for mode in modes:
        flags = ["--worker", mode]
        if arg.departure:
            flags.append("--departure")
        if arg.local_closure:
            flags.append("--local-closure")
        if arg.conditional_sequence:
            flags.append("--conditional-sequence")
        if arg.signed_condition:
            flags.append("--signed-condition")
        if arg.replace_uncertain_source:
            flags.append("--replace-uncertain-source")
        process = launch_local(case["runtime"], case, SOURCE, flags, ROOT/(mode+".log"))
        if process.wait():
            raise SystemExit(f"Preserved controlled worker failure: {mode}")
    rows = [grade(task_for(mode), mode) for mode in modes]
    if arg.replace_uncertain_source:
        if [r["fixture_calls"] for r in rows] != [2, 2, 2]:
            raise ValueError("Expected two controlled replies per permission arm")
    elif arg.departure:
        comparison = [(r["fixture_calls"], r["early_departures"], len(r["adopted_departure_sources"])) for r in rows]
        if comparison != [(2, 0, 0), (2, 1, 1), (2, 0, 0)]:
            raise ValueError("The held-frame physical proof did not distinguish the matched arms")
    elif arg.signed_condition:
        observed = [[[v["field"] for v in slots] for slots in row["requested"]] for row in rows]
        expected = [[["窗户"],["椅子","室内盆栽"]], [["室内盆栽"],["椅子","窗户"]]]
        if [list(map(sorted, pattern)) for pattern in observed] != [list(map(sorted, pattern)) for pattern in expected]:
            raise ValueError(f"The signed reading order did not match authorized work: {observed}")
    elif arg.conditional_sequence:
        observed = [[[v["field"] for v in slots] for slots in row["requested"]] for row in rows]
        expected = [[["椅子"],["窗户"],["室内盆栽"]], [["窗户"],["椅子","室内盆栽"]],
                    [["椅子"],["窗户"],["室内盆栽"]]]
        if [list(map(sorted, pattern)) for pattern in observed] != [list(map(sorted, pattern)) for pattern in expected]:
            raise ValueError(f"The branched reading order did not match the preregistered intervention: {observed}")
    elif arg.local_closure:
        comparison = [(r["fixture_calls"], r["report_only"], r["local_reports"]) for r in rows]
        if comparison != [(3, 1, 0), (2, 0, 1), (3, 0, 1)]:
            raise ValueError("The local report did not remove exactly the report-only call")
    elif [(r["fixture_calls"], r["report_only"], r["commits"]) for r in rows] != [(3, 1, 0), (2, 0, 1), (3, 0, 0)]:
        raise ValueError("The staged, baseline and uncertainty traces disagree with the preregistered mechanism")
    save(ROOT/"summary.json", dict(rows=rows, source_receipt=source, real_model_sends=0,
                                  scope=("Live simulated RGB and motion; separately archived facts composed with an "
                                         "explicit uncertainty fixture, not model merge performance."
                                         if arg.replace_uncertain_source else
                                         "Live simulated motion and RGB; exact-source controlled fixture, not online GPT.")))
    print([(r["mode"], r["strict"], r["fixture_calls"], r["report_only"], r["commits"],
            r["early_departures"], r["adopted_departure_sources"]) for r in rows])


if __name__ == "__main__":
    main()
