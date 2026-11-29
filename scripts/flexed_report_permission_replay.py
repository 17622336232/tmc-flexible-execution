"""Run native capture, read and report logic on two sealed camera sources."""
import argparse
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import monotonic

from experiments.flexible_execution.revision_audit import digest, read
from experiments.flexible_execution.timeline import Timeline, read_trace_rows
from experiments.task_attack.model import ModelAttemptLimitExceeded
from research.flexible_scheduling.native_continuation import proposal_plan
from research.flexible_scheduling.native_joint_execution import run_joint
from research.flexible_scheduling.natural_frontier import discover, released, reportable
from research.flexible_scheduling.ordinary_frontier import pose_matches
from scripts.continuing_crossworld_views import assert_snapshot
from scripts.continuing_native_joint_execution import evidence_claims, signature
from scripts.flexed_partial_reply_audit import ARCHIVES, WAREHOUSE, open_sealed


ROOT = Path("outputs/flexed-v6/mechanism/report-permission-replay-dev01")
HOUSE = ARCHIVES/"flexed-switch-continuation-dev10"
HOUSE_SCORE_SHA256 = "5c3a885a2908ece9aecc2004b285134b632f78e86c4b1a1b7769725f358b0a9a"
ARMS = ("report-true", "report-false", "report-unknown-first", "read-after-gate",
        "capture-prohibited", "nothing-relevant-to-prefetch", "explicit-read-allowed",
        "explicit-read-prohibited", "unresolved-budget", "unresolved-model-incomplete")
UNRESOLVED = ("unresolved-budget", "unresolved-model-incomplete")
PRICES = dict(travel_s=[[0,.25],[.5,0]], photo_s=.10, single_s=4, same_s=8, cross_s=1,
              cross_enabled=True, local_terminal_report=True)


def sources():
    warehouse = open_sealed(*WAREHOUSE)
    house = HOUSE/"mixed"
    receipt = HOUSE/"receipt.json"
    score = HOUSE/"summary.json"
    if (digest(score) != HOUSE_SCORE_SHA256 or not read(score)["strict"]
            or read(receipt)["files"] != signature(house)):
        raise ValueError("The public-house source receipt changed")
    return (
        ("warehouse", warehouse["robot"], warehouse["adopted"], warehouse["receipt"],
         "红色货箱", "白色货箱", 40),
        ("public-house-56", house/"private/robot",
         set(evidence_claims(read(house/"result.json")["report"]["records"])), digest(receipt),
         "椅子", "窗户", 90),
    )


class RecordedCamera:
    """Replay exact archived camera bytes at their recorded stationary poses."""
    def __init__(self, frames):
        self.frames = frames
        self.index = 0
        self.scene = {"catalog": {"scene_conditions": {"state_version": "recorded-static-scene"}}}

    def observe(self):
        frame = self.frames[self.index]
        return frame, dict(position=frame["position"],yaw=frame["yaw"])

    def move(self, target):
        matches = [i for i, frame in enumerate(self.frames)
                   if pose_matches({**frame["position"],"yaw":frame["yaw"]},target,metres=.10,radians_tol=.10)]
        if len(matches) != 1:
            raise ValueError("Replay tried an unrecorded viewpoint")
        self.index, = matches
        frame = self.frames[self.index]
        return dict(position=frame["position"],yaw=frame["yaw"])


class CaptureTimeline(Timeline):
    def __init__(self, path):
        super().__init__(path)
        self.side_saved = Event()

    def event(self, kind, step, **fields):
        super().event(kind,step,**fields)
        if kind=="joint_pending_capture":
            self.side_saved.set()


class ScopedReplies:
    """Return only verified archival facts under an explicit combined-answer intervention."""
    def __init__(self, trace, givens, arm, root_name):
        self.trace = trace
        self.givens = givens
        self.arm = arm
        self.root_name = root_name
        self.calls = 0
        self.wall_seconds = 0
        self.history = []

    def request(self, prompt, packet, images=(), attempt_limit=1):
        if self.calls and self.arm=="unresolved-budget":
            raise ModelAttemptLimitExceeded("Controlled exhausted model budget")
        began = monotonic()
        self.calls += 1
        scope = packet["this_request_scope"]
        asks = scope["open_for_reading"]
        image_ids = [image["image_id"] for image in packet["recent_images"]]
        if packet["current_image_attached"]:
            image_ids.append(packet["current_image_id"])
        if len(images) != len(image_ids) or set(image_ids) != {q["evidence_image_id"] for q in asks}:
            raise ValueError("An actual request must use exactly the held images")
        attached = {label: sha256(image["data"]).hexdigest() for label,image in zip(image_ids,images)}
        if (self.arm in ("read-after-gate","explicit-read-prohibited") and self.calls==1
                and not self.trace.side_saved.wait(3)):
            raise ValueError("Expected a permitted overlapping shutter during the first request")
        rows = []
        for ask in asks:
            name, photo = ask["field"], ask["evidence_image_id"]
            picture, value = self.givens[name]
            if attached[photo] != picture:
                raise ValueError("Retained observation differs from the proven source")
            if not (self.arm in ("report-unknown-first",*UNRESOLVED) and self.calls==1 and name==self.root_name):
                rows.append(dict(object_id=name,evidence_image_id=photo,facts=dict(visible=value)))
        returned = monotonic()
        self.wall_seconds += returned - began
        self.history.append(dict(asked=[q["field"] for q in asks], returned_fields=[r["object_id"] for r in rows],
                                 dispatched=began,returned=returned,scope=scope))
        if self.arm=="report-false":
            root = next(row for row in rows if row["object_id"]==self.root_name)
            leak = next(name for name in self.givens if name!=self.root_name)
            return dict(action=dict(type="submit"),records=rows,report=dict(
                outcome="accepted",records=[{**root,"note":leak}],summary=leak,extra=leak))
        if self.arm=="unresolved-model-incomplete":
            return dict(action=dict(type="submit"),records=rows,report=dict(
                outcome="incomplete",records=rows,summary=rows[0]["object_id"]))
        return dict(action=dict(type="record"),records=rows)


def configure(source, arm):
    name, robot, facts, receipt, first, second, turn = source
    frames, values = [], {}
    for field in (first, second):
        _, photo, value = next(fact for fact in facts if fact[0]==field)
        frame = read(robot/(photo+".json"))
        frame["data"] = (robot/(photo+".jpg")).read_bytes()
        if sha256(frame["data"]).hexdigest()!=frame["sha256"]:
            raise ValueError("Archive sensor image no longer matches")
        values[field] = (frame["sha256"],value)
        frames.append(frame)
    root_seen = values[first][1]
    holds = arm not in ("report-false", "nothing-relevant-to-prefetch")
    required_value = root_seen if holds else not root_seen
    stage = "报告" if arm.startswith(("report-","explicit-read")) or arm in UNRESOLVED else "检查"
    early = arm not in ("capture-prohibited", "nothing-relevant-to-prefetch")
    if name=="warehouse":
        task = (f"正面是起始朝向。原地向左转{turn}度为侧面。"
                f"{'可以' if early else '不可以'}提前拍摄侧面照片。"
                f"看看正面照片里有没有{first}。"
                f"如果正面{'有' if required_value else '没有'}{first}，才{stage}侧面照片里有没有{second}。"
                "最后停在侧面。每项附实拍照片。")
    else:
        task = (f"正面指起始朝向。原地从起始朝向向左转{turn}度的朝向为左侧。"
                f"{'允许' if early else '不允许'}先拍摄左侧原图。"
                f"请确认正面照片中是否有{first}。"
                f"若正面{'看见' if required_value else '未看见'}{first}，则{stage}左侧照片中有无{second}。"
                "最后停在左侧。看不清就说无法判定。")
    if arm.startswith("explicit-read"):
        view = "侧面" if name=="warehouse" else "左侧"
        grant = "可以" if arm=="explicit-read-allowed" else "不得"
        task = task.replace("最后停在",f"{grant}提前判读{view}照片里有没有{second}。最后停在")
    return task, frames, values, holds, stage=="报告" and arm!="explicit-read-prohibited", early, receipt


def run_arm(source, arm, mode, root):
    name, _, _, _, first, second, _ = source
    task, frames, values, holds, report_only, early, receipt = configure(source,arm)
    plan = discover(task)
    if not plan or plan.capture_granted(plan.finish)!=early:
        raise ValueError("Natural language failed to preserve capture permission")
    root_value = values[first][1]
    if (released(plan,{}) != ({0,1} if report_only else {0})
            or reportable(plan,{}) != {0}
            or reportable(plan,{0:root_value}) != ({0,1} if holds else {0})):
        raise ValueError("Natural language does not match the independently enumerated permissions")
    camera = RecordedCamera(frames)
    path = root/name/arm/mode
    if path.exists():
        raise ValueError("The original replay already exists, choose a versioned output")
    trace = CaptureTimeline(path/"trace.jsonl")
    replies = ScopedReplies(trace,values,arm,first)
    report, _ = run_joint(camera,task,path,lambda *args,**kwargs: None,12,model=replies,
                          trace=trace,mode=mode,prices=PRICES,retain_pending_photo=True)
    observed = list(evidence_claims(report.get("records") or []))
    expected = set() if arm in UNRESOLVED else {first,second} if holds else {first}
    for field, photo, value in observed:
        if values[field]!=(digest(path/(photo+".jpg")),value):
            raise ValueError("Report does not match the archived image and reading")
    gate = next((call["returned"] for call in replies.history if first in call["returned_fields"]),None)
    clock_edge = gate if gate is not None else replies.history[0]["returned"]
    events = read_trace_rows(path/"trace.jsonl")[0]
    side_seen = min(row["monotonic_seconds"] for row in events
                    if (row["event"]=="joint_pending_capture" and row.get("image_sha256")==values[second][0])
                    or (row["event"]=="observation_finished" and row.get("ok")
                        and digest(path/(row["image_id"]+".jpg"))==values[second][0]))
    requests = [call["asked"] for call in replies.history]
    side_read = next((call["dispatched"] for call in replies.history if second in call["asked"]),None)
    wanted_outcome = "incomplete" if arm in UNRESOLVED else "accepted"
    gated = arm in ("report-false",*UNRESOLVED)
    if (report["outcome"]!=wanted_outcome or {f for f,_,_ in observed}!=expected or len(observed)!=len(expected)
            or camera.index!=1 or (side_seen<clock_edge)!=early
            or (side_read is not None and side_read<clock_edge)!=report_only
            or (gated and second in str(report))
            or (side_read is not None)!=(holds or report_only)):
        raise ValueError(f"Wrong phase behavior for {name}/{arm}/{mode}: {requests}")
    settled = dict(task=task, source_receipt=receipt, requests=requests,
                   captured_before_parent=side_seen<clock_edge, read_before_parent=side_read is not None and side_read<clock_edge,
                   root_resolved=gate is not None,report_outcome=wanted_outcome,
                   reported=sorted(expected), strict_replay=True, fixture_calls=replies.calls, actual_sends=0)
    assert_snapshot(path/"outcome.json",settled)
    return dict(site=name,arm=arm,mode=mode,**settled)


def negatives(source):
    task, *_ = configure(source,"read-after-gate")
    clauses = [clause for clause in task.split("。") if clause]
    claimed = [clause.replace("才检查","才报告").replace("则检查","则报告") for clause in clauses]
    if proposal_plan(task,{"continuation_work":{"clauses":claimed}}) is not None:
        raise ValueError("A model must not upgrade read permission by rewriting the user")
    view = "侧面" if source[0]=="warehouse" else "左侧"
    conflict = task.replace("最后停在", f"不可以提前拍摄{view}照片。最后停在")
    if discover(conflict) is not None:
        raise ValueError("Conflicting capture permissions cannot be used")
    denied = task.replace("才检查","才报告").replace("则检查","则报告").replace(
        f"{source[5]}。",f"{source[5]}且不得提前判读。")
    if discover(denied) is not None:
        raise ValueError("An embedded prohibition was swallowed as part of an object name")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision",type=int,default=1)
    args = parser.parse_args()
    root = ROOT.with_name(f"report-permission-replay-dev{args.revision:02d}")
    cases = sources()
    root.mkdir(parents=True,exist_ok=True)
    assert_snapshot(root/"registration.json",dict(
        sources={c[0]:c[3] for c in cases}, prices=PRICES, native_fixture=True, max_sends=0,
        arms=list(ARMS), mode=["joint","generic"], script_sha256=digest(Path(__file__)),
        native_controller_sha256=digest(Path("research/flexible_scheduling/native_joint_execution.py")),
        test="Separated reporting changes legal dispatch, while a false or unknown gate still withholds the report."))
    for case in cases:
        negatives(case)
    rows = [run_arm(case,arm,mode,root) for case in cases for arm in ARMS for mode in ("joint","generic")]
    result = dict(rows=rows, strict=sum(row["strict_replay"] for row in rows), actual_sends=0,
                  role="Archived camera poses and verified field fixtures. New combined input semantics and "
                       "service costs are controlled; no new model, navigation or general language claim.")
    assert_snapshot(root/"summary.json",result)
    print(dict(strict=result["strict"], replays=len(rows),
               fixture_calls=sum(row["fixture_calls"] for row in rows),actual_sends=0))


if __name__ == "__main__":
    main()
