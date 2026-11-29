"""Test native named inspection with sealed ordinary replies and measured camera views."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

from experiments.flexible_execution.revision_audit import digest, read, save
from experiments.flexible_execution.timeline import Timeline, read_trace_rows
from experiments.task_attack.model import ModelAttemptLimitExceeded
from research.flexible_scheduling.native_joint_execution import run_joint
from research.flexible_scheduling.native_object_scope import named_scope
from scripts.flexed_report_permission_replay import PRICES, RecordedCamera


SOURCES = {
    "cracks-prim": (
        "revision-study/dev-cracks-prim", 4,
        "0c2f6f25f5b686d8997b6d2d317f778d02a18fb9154fe3702b7cc9b9e94b1728",
        "408939868d567a283fc3ddbe89f025a2154f439111384427381f3380742d8f89",
    ),
    "cracks-row": (
        "continuing/native-views-dev01/cracked-row", 5,
        "4f348a91bbb921a3a3607b2fdf4985d13a629e99d6015732e7c97c28379ddea4",
        "2913261b35925649cbe64e9bfee840e9fa1dc8076a617e438ea48ff49e80f305",
    ),
    "split-photos": (
        "continuing/coordinated-handoff-dev03/equipment-inspection-03", 4,
        "546c2aee312863296b564bff4a8eb9af0a096f6502dad7aed2507f22192651e6",
        "302a26a1056688a328021d304aa16a59ebd2a149e0f5c127f1dde57beee20f19",
    ),
}
TASKS = (
    "只检查编号为 EQ-01、EQ-02 的设备正面外壳，逐台报告是否有裂纹并保留图像证据。",
    "请仅巡检 EQ-01 和 EQ-02 的设备正面外壳，分别说明是否有裂纹并附实拍照片。",
)
ARMS = (
    "known", "cheap-pair", "expensive-pair", "partial-pair", "no-attestation",
    "missing-object", "stale-scene", "open-row", "draft-report", "nonrecord-pair", "timeout-pair", "no-native-epoch",
)
MODES = ("joint", "generic", "common-serial")


class VisitRecorder(RecordedCamera):
    def __init__(self, frames):
        super().__init__(frames)
        self.visits = []

    def move(self, target):
        result = super().move(target)
        self.visits.append(self.frames[self.index]["sha256"])
        return result


def hydrate(name):
    path, step, log_hash, coverage_hash = SOURCES[name]
    episode = Path("outputs") / path / "original-gpt"
    private = episode / "private/robot"
    log = private / "model_calls.jsonl"
    grading = episode / "clean_coverage.json"
    if digest(log) != log_hash or digest(grading) != coverage_hash:
        raise ValueError("Source log or independent coverage changed")
    coverage = read(grading)
    if not coverage["complete"] or not coverage["report_correct"]:
        raise ValueError("The old source did not pass independent coverage")
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    ordinary = entries[step - 1]
    packet = ordinary["input"]
    attached = [item["image_id"] for item in packet["recent_images"]] + [packet["current_image_id"]]
    photos = {}
    for image in [*attached, f"onboard_{step+1:04d}"]:
        frame = read(private / (image + ".json"))
        raw = private / (image + ".jpg")
        if digest(raw) != frame["sha256"]:
            raise ValueError("Archived pixels differ")
        photos[image] = {**frame, "data": raw.read_bytes()}
    if [photos[image]["sha256"] for image in attached] != ordinary["image_sha256"]:
        raise ValueError("Archived attachment does not match the actual request")
    rows = ordinary["output"]["records"]
    expected = {}
    for row in rows:
        key, image = row["object_id"], row["evidence_image_id"]
        if (image not in attached or image not in coverage["supported_by_frame"][key]["cracked"]
                or key not in row["note"] or type(row["facts"]["cracked"]) is not bool):
            raise ValueError("Archived attribute lacks independent same-source evidence")
        expected[key] = (photos[image]["sha256"], row["facts"]["cracked"])
    if set(expected) != {"EQ-01", "EQ-02"}:
        raise ValueError("Archived source does not match the registered roster")
    order = ["onboard_0003"] if name == "split-photos" else []
    order.extend([packet["current_image_id"], f"onboard_{step+1:04d}"])
    return ordinary, expected, [photos[image] for image in order], entries[step - 2]["output"]["action"]


class RecordedReplies:
    """Project qualified archival observations into the new optional reply fields."""
    def __init__(self, source, camera, arm):
        self.ordinary, self.expected, _, self.previous_action = source
        self.camera, self.arm = camera, arm
        self.calls = 0
        self.wall_seconds = 0.
        self.history = []

    def request(self, prompt, packet, images, attempt_limit=2):
        self.calls += 1
        current = packet["current_image_id"]
        ids = [item["image_id"] for item in packet["recent_images"]] + [current]
        if len(ids) != len(images):
            raise ValueError("Fixture received inconsistent image labels")
        attached = {sha256(image["data"]).hexdigest(): key for key, image in zip(ids, images)}
        scope = packet.get("named_inspection")
        asks = scope.get("read_now", []) if scope else []
        self.history.append(dict(requests=asks, image_ids=ids, slot=current, recognized=scope is not None))
        if self.calls > 3:
            raise ModelAttemptLimitExceeded("Stop at the registered fixture boundary")
        rows = [
            dict(object_id=key, facts=dict(cracked=value), evidence_image_id=attached[photo])
            for key, (photo, value) in self.expected.items() if photo in attached
        ]
        sightings = [dict(object_id=row["object_id"], field="cracked", evidence_image_id=row["evidence_image_id"])
                     for row in rows]
        if asks:
            if (attempt_limit != 1 or len(ids) != 1 or len(asks) != 2 or len(rows) != 2
                    or {(item["object_id"], item["field"], item["evidence_image_id"]) for item in asks} !=
                       {(item["object_id"], "cracked", current) for item in rows}):
                raise ValueError("A paired call included an unsupported reading or source")
            if self.arm == "timeout-pair":
                from uav_bridge.responses_transport import TransportError
                raise TransportError("timeout", "Registered synthetic timeout")
            action = self.ordinary["output"]["action"] if self.arm == "nonrecord-pair" else dict(type="record")
            return dict(action=action, named_scope_sources=sightings,
                        records=rows[:1] if self.arm == "partial-pair" else rows)
        if self.arm == "split-photos" and self.calls == 1:
            return dict(action=self.previous_action, records=[], named_scope_sources=sightings)
        if self.arm == "stale-scene" and self.calls == 1:
            self.camera.scene["catalog"]["scene_conditions"]["state_version"] = "new-scene"
        if self.calls == 1 or (self.arm == "split-photos" and self.calls == 2):
            base = dict(action=self.ordinary["output"]["action"], records=rows, named_scope_sources=sightings)
            if self.arm in ("cheap-pair", "expensive-pair", "partial-pair", "split-photos", "stale-scene",
                            "draft-report", "nonrecord-pair", "timeout-pair"):
                base["records"] = []
            if self.arm == "draft-report":
                base["report"] = dict(outcome="accepted", records=rows)
            if self.arm == "no-attestation":
                # A bare observation with the right ID from task memory has no source attestation.
                base["named_scope_sources"] = sightings[:1]
            return base
        if self.arm == "expensive-pair" or (self.arm == "cheap-pair" and self.calls == 2) or self.arm == "split-photos":
            return dict(action=dict(type="record"), named_scope_sources=sightings, records=rows)
        if self.arm in ("no-attestation", "missing-object", "stale-scene") and self.calls == 2:
            return dict(action=dict(type="submit"), records=[], report=dict(outcome="accepted", records=rows))
        return dict(action=dict(type="submit"), records=[], report=dict(outcome="incomplete", records=[]))


def run_arm(name, source, task, arm, mode, root):
    ordinary, expected, frames, _ = source
    if arm == "missing-object":
        task = task.replace("EQ-02", "EQ-02、EQ-03")
    if arm == "open-row":
        task = ordinary["input"]["authorized_task"]
    camera = VisitRecorder(frames)
    if arm == "no-native-epoch":
        camera.scene["catalog"]["scene_conditions"] = ordinary["input"]["scene_conditions"].copy()
    mock = RecordedReplies(source, camera, arm)
    directory = root / name / arm / mode
    trace = Timeline(directory / "trace.jsonl")
    pair = dict(pair_seconds=8 if arm in ("expensive-pair", "draft-report") else 1,
                recovery_seconds=1, separate_seconds=6)
    report, _ = run_joint(camera, task, directory, lambda *args, **kwargs: None, 12, model=mock,
                          trace=trace, mode=mode, prices={**PRICES, "named_scope_pair": pair})
    paired = sum(bool(entry["requests"]) for entry in mock.history)
    scheduled = arm in ("cheap-pair", "partial-pair", "nonrecord-pair", "timeout-pair") and mode in ("joint", "generic")
    complete = arm in ("known", "cheap-pair", "expensive-pair", "split-photos", "no-attestation")
    moves = (2 if arm == "split-photos" else
             0 if arm == "known" or (arm == "cheap-pair" and scheduled) else 1)
    if (paired != int(scheduled) or len(camera.visits) != moves
            or report["outcome"] != ("accepted" if complete else "incomplete")
            or any(entry["recognized"] != (arm not in ("open-row", "no-native-epoch")) for entry in mock.history)):
        raise ValueError(f"Unexpected execution: {name}/{arm}/{mode}")
    found = {row["object_id"]: (digest(directory / (row["evidence_image_id"] + ".jpg")), row["facts"]["cracked"])
             for row in report["records"]}
    if len(found) != len(report["records"]) or any(expected.get(key) != value for key, value in found.items()):
        raise ValueError("Report contains a value without its independently verified source")
    required = set(expected) if complete or arm == "missing-object" else (
        {"EQ-01"} if arm == "partial-pair" and scheduled else set()
    )
    if set(found) != required:
        raise ValueError(f"Unexpected report evidence: {name}/{arm}/{mode}")
    result = dict(source=name, arm=arm, mode=mode, task=task, outcome=report["outcome"],
                  actual_sends=0, fixture_calls=mock.calls, paired_calls=paired, movements=moves,
                  reported=sorted(found), control_prices=pair, calls=mock.history)
    save(directory / "outcome.json", result)
    return result


def replay_real_reply(revision):
    from scripts.flexed_last_read_probe import probe_signature
    from scripts.flexed_named_scope_probe import EPISODE, RECEIPT, SOURCE, FrozenObservation

    receipt = read(RECEIPT)
    if receipt["sends"] != 1 or receipt["files"] != probe_signature(EPISODE):
        raise ValueError("The sealed ordinary model reply no longer matches")
    call, = read_trace_rows(EPISODE / "model_calls.jsonl")[0]
    source, expected, frames, _ = hydrate(SOURCE)
    root = Path(f"outputs/flexed-v6/mechanism/native-named-real-reply-dev{revision:02d}")
    root.mkdir()
    results = []

    class SealedReply:
        wall_seconds = 0.
        calls = 0

        def request(self, prompt, packet, photos):
            self.calls += 1
            canonical = {**packet, "execution_clock": call["input"]["execution_clock"]}
            if (self.calls != 1 or canonical != call["input"]
                    or sha256(prompt.encode()).hexdigest() != call["instructions_sha256"]
                    or [sha256(photo["data"]).hexdigest() for photo in photos] != call["image_sha256"]):
                raise ValueError("The replay no longer matches the actual dispatched request")
            return call["output"]

    for mode in MODES:
        directory = root / mode
        trace = Timeline(directory / "trace.jsonl")
        fixture = SealedReply()
        report, _ = run_joint(FrozenObservation(frames[0], source["input"]), TASKS[0], directory,
                              lambda *args, **kwargs: None, 120, model=fixture, trace=trace, mode=mode, prices={})
        events = read_trace_rows(directory / "trace.jsonl")[0]
        reported = {row["object_id"]: (digest(directory / (row["evidence_image_id"] + ".jpg")), row["facts"]["cracked"])
                    for row in report["records"]}
        if (report["outcome"] != "accepted" or reported != expected
                or sum(event["event"] == "named_scope_evidence_adopted" for event in events) != 2
                or any(event["event"] == "named_scope_schedule_changed" for event in events)):
            raise ValueError("The real first reply did not close the recorded roster directly")
        results.append(dict(mode=mode, reported=sorted(reported), report_sha256=digest(directory / "report.json"),
                            replayed_replies=fixture.calls, actual_sends=0, schedule_changed=False))
    result = dict(source_receipt_sha256=digest(RECEIPT), actual_new_sends=0, results=results)
    save(root / "summary.json", result)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument("--sealed-real", action="store_true")
    args = parser.parse_args()
    if args.sealed_real:
        replay_real_reply(args.revision)
        return
    root = Path(f"outputs/flexed-v6/mechanism/native-object-scope-dev{args.revision:02d}")
    if root.exists():
        raise ValueError("Use a new revision to preserve the existing attempt")
    loaded = {name: hydrate(name) for name in SOURCES}
    if [len({photo for photo, _ in item[1].values()}) for item in loaded.values()] != [1, 1, 2]:
        raise ValueError("The real common-photo and separate-photo witnesses differ")
    rejected = (
        TASKS[0] + "整排查完再交付。",
        TASKS[0].replace("只检查", "检查"),
        TASKS[0].replace("EQ-02", "EQ-01"),
        TASKS[0].replace("EQ-02", "EQ-0 2"),
        TASKS[0].replace("并保留图像证据", "，等第二台检测完成才允许检查第一台"),
    )
    if any(named_scope(task) is not None for task in rejected):
        raise ValueError("An unresolved user constraint was silently accepted")
    root.mkdir(parents=True)
    save(root / "registration.json", dict(sources=SOURCES, tasks=TASKS, arms=ARMS, modes=MODES,
         fixture="Project verified findings into candidate sources. For pair arms withhold the ordinary facts.",
         scope="Two same-layout device observations plus one separate-image source. No natural online rounds.",
         actual_send_budget=0))
    results = [
        run_arm(name, loaded[name], task, arm, mode, root)
        for name, task in zip(("cracks-prim", "cracks-row"), TASKS)
        for arm in ARMS for mode in MODES if mode != "common-serial" or arm in ("cheap-pair", "partial-pair")
    ]
    results.extend(run_arm("split-photos", loaded["split-photos"], TASKS[0], "split-photos", mode, root)
                   for mode in ("joint", "generic"))
    summary = dict(replays=len(results), outcome_counts=dict(Counter(row["outcome"] for row in results)),
                   paired_calls=sum(row["paired_calls"] for row in results),
                   fixture_calls=sum(row["fixture_calls"] for row in results), actual_sends=0,
                   source_count=len(SOURCES), forbidden_parser_cases=len(rejected), results=results)
    save(root / "summary.json", summary)
    print({key: value for key, value in summary.items() if key != "results"})


if __name__ == "__main__":
    main()
