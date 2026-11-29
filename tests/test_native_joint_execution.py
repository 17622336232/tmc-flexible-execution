import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import unittest

from experiments.flexible_execution.timeline import Timeline,read_trace_rows
from research.flexible_scheduling.native_joint_execution import NativeJointExecution, PendingCamera, run_joint
from test_native_continuation import CLAUSES


TASK=("正面是起始朝向。原地向左转40度为侧面。看看正面照片里有没有红色货箱。"
      "也看看侧面照片里有没有蓝色货箱。如果正面有红色货箱，再检查侧面照片里有没有白色货箱。"
      "可以在等待时提前拍摄侧面照片。最后停在侧面。")
PRICES=dict(travel_s=[[0,1],[1,0]],photo_s=.1,single_s=12,same_s=14,cross_s=60,cross_enabled=True)


class Camera:
    scene={"catalog":{"scene_conditions":{}}}
    def __init__(self):
        self.position={"x":-4.,"y":-3.,"z":1.}
        self.yaw=.4
        self.side=Event()
        self.side_photo=Event()
        self.observations=0

    def observe(self):
        self.observations+=1
        if self.side.is_set():
            self.side_photo.set()
        geo=dict(position=self.position,yaw=self.yaw)
        frame=dict(**geo,ros_stamp=self.observations,data=(f"view-{self.yaw}-{self.observations}").encode())
        return frame,geo

    def move(self, goal):
        self.yaw=goal["yaw"]
        self.side.set()
        return dict(position=self.position,yaw=self.yaw)


class ReplyModel:
    def __init__(self,camera,*,first_wait):
        self.calls=0
        self.wall_seconds=0
        self.camera=camera
        self.first_wait=first_wait
        self.requests=[]

    def request(self, prompt,payload,images,attempt_limit=1):
        self.calls+=1
        scope=payload.get("this_request_scope",{})
        allowed=scope.get("open_for_reading",[])
        self.requests.append((allowed,images))
        rows=[]
        for spec in allowed:
            name=spec["field"]
            rows.append(dict(object_id=name,facts=dict(visible=name!="白色货箱"),
                             evidence_image_id=spec["evidence_image_id"],note="source bound"))
        if [q["field"] for q in allowed]==["红色货箱"]:
            if not self.first_wait.wait(2):
                raise RuntimeError("The request did not observe the legal concurrent move")
            # Model wanted repeat movement from its inference anchor. Runtime must not repeat it.
            return dict(action=dict(type="move",goal={**self.camera.position,"yaw":2.4}),records=rows)
        if len(allowed)==2:
            previous=scope["observed_facts"]
            return dict(action=dict(type="submit"),records=rows,
                        report=dict(outcome="accepted",records=previous+rows,summary="confirmed"))
        raise RuntimeError("Unexpected ordinary controller dispatch")


class NativeJointExecutionTest(unittest.TestCase):
    def test_incomplete_pair_retains_legal_findings_and_does_not_repeat_empty_group(self):
        task = ("正面是起始朝向。原地向左转40度为侧面。看看正面照片里有没有红色货箱。"
                "也看看正面照片里有没有蓝色货箱。如果正面有红色货箱，再检查侧面照片里有没有白色货箱。"
                "最后恢复起始朝向。")
        fields = {"红色货箱", "蓝色货箱"}
        prices = {**PRICES, "same_s": .1, "cross_enabled": False, "local_terminal_report": True,
                  "scoped_delivery_history": [{
                      "fields": [dict(name=name, view="front") for name in sorted(fields)],
                      "returned_fields": [sorted(fields), sorted(fields)],
                  }]}
        for mode in ("joint", "generic"):
            for empty in (True, False):
                with self.subTest(mode=mode, empty=empty), TemporaryDirectory() as temp:
                    calls = []

                    class Model:
                        calls = 0
                        wall_seconds = 0
                        deadline_monotonic = monotonic()+10

                        def request(self, prompt, packet, images, attempt_limit=1):
                            self.calls += 1
                            ask = packet["this_request_scope"]["open_for_reading"]
                            calls.append(ask)
                            # An unrequested dependent claim must never pass, even
                            # when an actual answer to its parent is in this reply.
                            rows = [dict(object_id=item["field"], evidence_image_id=item["evidence_image_id"],
                                         facts=dict(visible=item["field"] == "蓝色货箱"), note="fixture")
                                    for item in ask if self.calls > 1 or not empty and item["field"] == "红色货箱"]
                            if self.calls == 1:
                                rows.append(dict(object_id="白色货箱", evidence_image_id=ask[0]["evidence_image_id"],
                                                 facts=dict(visible=True)))
                            return dict(action=dict(type="record"), records=rows)

                    folder = Path(temp)
                    trace = Timeline(folder/"timeline.jsonl")
                    report, _ = run_joint(Camera(), task, folder, lambda *args, **kwargs: None, 10,
                                          model=Model(), trace=trace, mode=mode, prices=prices)
                    self.assertEqual(report["outcome"], "accepted")
                    self.assertEqual({r["object_id"]: r["facts"]["visible"] for r in report["records"]},
                                     {"红色货箱": False, "蓝色货箱": True})
                    self.assertEqual({q["field"] for q in calls[0]}, fields)
                    self.assertTrue(all(len(ask) == 1 for ask in calls[1:]))
                    self.assertEqual(len(calls), 3 if empty else 2)
                    rows = read_trace_rows(folder/"timeline.jsonl")[0]
                    delivery, = (row for row in rows if row["event"] == "joint_pair_delivery")
                    self.assertEqual(delivery["pair_exhausted"], empty)
                    self.assertEqual(set(delivery["returned"]), set() if empty else {"红色货箱"})
                    self.assertEqual(set(delivery["missing"]), fields if empty else {"蓝色货箱"})

    def test_measured_native_turn_can_change_whether_a_read_waits_for_the_photo(self):
        from scripts.continuing_native_joint_execution import apply_native_motion_history
        from scripts.flexed_source_merge_sensitivity import CHOOSE, TASK
        from research.flexible_scheduling.natural_frontier import discover

        task = TASK.format(first=CHOOSE, permission="可以")
        prices = dict(travel_s=[[0, .169], [.62, 0]], photo_s=.12, single_s=5, same_s=9,
                      cross_s=101.4, cross_enabled=True, calibrated_return=True)
        photos = {"onboard_0001": "front"}
        rows = [dict(world=world, source=0, target=90, end_wall_s=end, seconds=seconds, capture_s=.12)
                for world, end, seconds in (("this-world", 1, .92), ("other-world", 2, .2),
                                            ("this-world", 3, .96))]
        with TemporaryDirectory() as name:
            folder = Path(name)
            first = NativeJointExecution(task, folder, Timeline(folder/"preflight.jsonl"), "joint", prices)
            plan, _, _ = first.planned(photos, "front", 240)
            self.assertEqual(plan.motion, (1, True))
            self.assertEqual(plan.reads, ())
            apply_native_motion_history(prices, discover(task), "this-world", rows)
            for mode in ("joint", "generic"):
                current = NativeJointExecution(task, folder, Timeline(folder/(mode+".jsonl")), mode, prices)
                plan, _, logged = current.planned(photos, "front", 240)
                self.assertEqual(plan.motion, (1, True))
                self.assertEqual(plan.reads, ((0, 1),))
                self.assertAlmostEqual(logged["travel_s"][0][1], .94)
                self.assertEqual(logged["travel_s"][1][0], .62)

    def test_initial_shared_photo_read_receives_its_actual_view_and_starting_orientation(self):
        from scripts.flexed_source_merge_sensitivity import CHOOSE, TASK

        camera = Camera()
        task = TASK.format(first=CHOOSE, permission="可以")
        prices = dict(travel_s=[[0, 1], [1, 0]], photo_s=.12, single_s=10, same_s=6,
                      cross_s=100, cross_enabled=True, calibrated_return=True, local_terminal_report=True)
        requests = []

        class Model:
            calls = 0
            wall_seconds = 0
            deadline_monotonic = monotonic() + 10

            def request(self, prompt, packet, images, attempt_limit=1):
                self.calls += 1
                scope = packet["this_request_scope"]
                requests.append(scope)
                records = [dict(object_id=q["field"], evidence_image_id=q["evidence_image_id"],
                                facts=dict(visible=q["field"] == "窗户"), note="fixture")
                           for q in scope["open_for_reading"]]
                return dict(action=dict(type="record"), records=records)

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            report, _ = run_joint(camera, task, folder, lambda *args, **kwargs: None, 10,
                                  model=Model(), trace=Timeline(folder/"timeline.jsonl"), mode="joint", prices=prices)
        self.assertEqual(report["outcome"], "accepted")
        self.assertEqual([[item["field"] for item in scope["open_for_reading"]] for scope in requests],
                         [["椅子", "窗户"], ["电视"]])
        left_id = requests[0]["open_for_reading"][0]["evidence_image_id"]
        self.assertEqual(requests[0]["viewpoint_reference"],
                         dict(start_yaw_radians=.4, current_view="left", evidence_views={left_id: "left"}))
        self.assertEqual(requests[1]["viewpoint_reference"]["evidence_views"], {left_id: "left"})
        self.assertAlmostEqual(camera.yaw, .4)

    def test_partial_same_photo_read_switches_only_with_explicit_user_and_model_permission(self):
        from hashlib import sha256
        from experiments.flexible_execution.revision_audit import read
        from experiments.task_attack.runtime import append_json
        from research.flexible_scheduling.natural_frontier import discover, source_map
        from scripts.continuing_native_joint_execution import runtime_bindings
        from scripts.flexed_source_merge_sensitivity import CHOOSE, TASK

        suffix = "，若这张照片无法判定，可以改用另一处的实拍照片"
        cases = [(allowed, explicit, 4) for allowed in (True, False) for explicit in (True, False)]
        cases.append((True, True, 60))
        for allowed, explicit_uncertainty, cross_cost in cases:
            with self.subTest(allowed=allowed, explicit=explicit_uncertainty, cross_cost=cross_cost), TemporaryDirectory() as temp:
                prices = dict(travel_s=[[0, 1], [1, 0]], photo_s=.12, single_s=10, same_s=6,
                              cross_s=cross_cost, cross_enabled=True, calibrated_return=True, local_terminal_report=True,
                              scoped_service_history=[{
                                  "fields": [{"name": "椅子", "view": "front"}, {"name": "窗户", "view": "left"}],
                                  "observations": [{"seconds": 70, "delivered": True}] * 2,
                              }])
                task = TASK.format(first=CHOOSE + (suffix if allowed else ""), permission="可以")
                ep = Path(temp)
                directory = ep/"private/robot"
                directory.mkdir(parents=True)
                camera = Camera()
                rosters = []

                class Model:
                    calls = 0
                    wall_seconds = 0
                    deadline_monotonic = monotonic() + 10
                    log = directory/"model_calls.jsonl"

                    def request(self, prompt, packet, images, attempt_limit=1):
                        dispatched = monotonic()
                        self.calls += 1
                        scope = packet["this_request_scope"]["open_for_reading"]
                        rosters.append(scope)
                        records = [dict(object_id=q["field"], evidence_image_id=q["evidence_image_id"],
                                        facts=dict(visible=q["field"] == "窗户"), note="fixture")
                                   for q in scope if q["field"] != "椅子" or self.calls > 1]
                        reply = dict(action=dict(type="record"), records=records)
                        if self.calls == 1 and explicit_uncertainty:
                            reply["unresolved_readings"] = [q for q in scope if q["field"] == "椅子"]
                        append_json(self.log, dict(model="gpt-6.1-terra", reasoning_effort="max",
                            dispatched_monotonic_seconds=dispatched, return_monotonic_seconds=monotonic(),
                            logical_job_attempt=self.calls,
                            input=packet, output=reply,
                            image_sha256=[sha256(image["data"]).hexdigest() for image in images]))
                        return reply

                report, _ = run_joint(camera, task, directory, lambda *args, **kwargs: None, 10,
                                      model=Model(), trace=Timeline(directory/"timeline.jsonl"),
                                      mode="joint", prices=prices)
                self.assertEqual(report["outcome"], "accepted")
                self.assertEqual([[item["field"] for item in scope] for scope in rosters],
                                 [["椅子", "窗户"], ["椅子", "电视"]])
                self.assertEqual(rosters[1][1]["evidence_image_id"], rosters[0][1]["evidence_image_id"])
                replaced = rosters[1][0]["evidence_image_id"] != rosters[0][0]["evidence_image_id"]
                self.assertEqual(replaced, allowed and explicit_uncertainty and cross_cost < 6)
                frames = [read(path) for path in sorted(directory.glob("onboard_*.json"))]
                plan = discover(task)
                poses = source_map(plan, frames[0], frames)
                _, issues, calls = runtime_bindings(ep, plan, poses)
                self.assertEqual(issues, [])
                if replaced:
                    late = (calls[0]["return_monotonic_seconds"]+calls[0]["dispatched_monotonic_seconds"])/2
                    timeline = directory/"timeline.jsonl"
                    events = read_trace_rows(timeline)[0]
                    event = next(row for row in events if row["event"] == "observation_finished"
                                 and row["image_id"] == rosters[1][0]["evidence_image_id"])
                    event["monotonic_seconds"] = late
                    import json
                    timeline.write_text("\n".join(json.dumps(row) for row in events)+"\n")
                    _, issues, _ = runtime_bindings(ep, plan, poses)
                    self.assertIn("alternative-source-reselected", {issue["kind"] for issue in issues})

    def test_alternative_leaf_reuses_only_the_chosen_photo_even_after_inconclusive_reply(self):
        task = ("正面是起始朝向。原地从起始朝向向左转90度为左侧。"
                "原地从起始朝向向右转90度为右侧。看看正面照片里有没有椅子。"
                "也看看左侧照片里有没有窗户。如果左侧有窗户，再从左侧或右侧任选一张照片，"
                "看看里面有没有电视。可以在等待时提前拍摄左侧照片。最后恢复起始朝向。")
        prices = dict(travel_s=[[0,1,1],[1,0,2],[1,2,0]],photo_s=.1,single_s=10,same_s=17,
                      cross_s=60,cross_enabled=True,calibrated_return=True,terminal_rewrite=True,
                      local_terminal_report=True)

        class RecordingModel:
            calls = 0
            wall_seconds = 0
            terminal_reads = []

            def request(self, prompt, packet, images, attempt_limit=1):
                self.calls += 1
                item, = packet["this_request_scope"]["open_for_reading"]
                field, photo = item["field"], item["evidence_image_id"]
                records = [dict(object_id=field,evidence_image_id=photo,facts={"visible": field=="窗户"})]
                if field == "电视":
                    self.terminal_reads.append((photo,images[0]["data"]))
                    if len(self.terminal_reads) == 1:
                        records = []
                return dict(action={"type":"record"},records=records)

        for method in ("joint", "generic"):
            with self.subTest(method=method), TemporaryDirectory() as directory:
                folder = Path(directory)
                camera = Camera()
                model = RecordingModel()
                model.terminal_reads = []
                report, stats = run_joint(camera, task, folder, lambda *a, **k:None, 30,
                    model=model, trace=Timeline(folder/"timeline.jsonl"), mode=method, prices=prices)
                self.assertEqual(report["outcome"], "accepted")
                self.assertEqual(stats["calls"], 4)
                self.assertEqual(model.terminal_reads[0], model.terminal_reads[1])
                tv = next(row for row in report["records"] if row["object_id"]=="电视")
                self.assertEqual(tv["evidence_image_id"], model.terminal_reads[0][0])
                self.assertAlmostEqual(camera.yaw, .4)

    def test_cheap_cross_read_cannot_force_a_prohibited_early_gather(self):
        task = TASK.replace("可以在等待时提前拍摄侧面照片", "不允许提前拍摄侧面照片")
        pose = dict(position=dict(x=1, y=2, z=3), yaw=.4)
        for mode in ("joint", "generic", "strong-prefetch", "strong-async", "common-serial"):
            with self.subTest(mode=mode):
                controller = NativeJointExecution(task, Path("."), None, mode, {**PRICES, "cross_s": 2})
                controller.anchor = pose
                action, ready, _ = controller.planned({"initial": "front"}, "front", 120)
                self.assertFalse(ready)
                self.assertFalse(action.motion)
                self.assertEqual(action.reads, ((0, 1),))
                controller.observer.prior = {0: True}
                action, _, _ = controller.planned({"initial": "front"}, "front", 120)
                self.assertIsNotNone(controller.authorized_motion(action, "front"))

    def test_closed_false_branch_reaches_unobserved_final_view(self):
        task = TASK.replace("也看看侧面照片里有没有蓝色货箱。", "").replace(
            "可以在等待时提前拍摄侧面照片", "不允许提前拍摄侧面照片")
        for mode in ("joint", "generic", "strong-prefetch", "strong-async", "common-serial"):
            with self.subTest(mode=mode):
                controller = NativeJointExecution(task, Path("."), None, mode, PRICES)
                action, _, _ = controller.planned({"initial": "front"}, "front", 120)
                self.assertEqual(action.reads, ((0, 1),))
                self.assertFalse(action.motion)
                controller.observer.prior = {0: False}
                for views in ({"initial": "front"}, {"initial": "front", "prior_side": "side"}):
                    action, ready, prices = controller.planned(views, "front", 120)
                    self.assertFalse(ready)
                    self.assertEqual(action.motion, (1, True))
                    self.assertFalse(action.reads)
                    self.assertAlmostEqual(prices["expected_remaining_s"], 1.1)

    def test_field_prices_change_native_dispatch_only_with_admitted_history(self):
        task = TASK.replace("如果正面有红色货箱，再检查侧面照片里有没有白色货箱。", "")
        scope = dict(fields=[dict(name="红色货箱", view="front"), dict(name="蓝色货箱", view="side")], observations=[
            dict(seconds=2, delivered=True, independently_correct=True),
            dict(seconds=2, delivered=True, independently_correct=True)])
        for observations, remaining, expected in (
                ([], 120, ((0, 1),)), ([scope], 120, ((2, 3),)), ([scope], 30, ((2, 3),))):
            with self.subTest(observations=bool(observations), remaining=remaining):
                controller = NativeJointExecution(task, Path("."), None, "joint",
                    {**PRICES, "scoped_service_history": observations})
                action, _, _ = controller.planned({"a": "front", "b": "side"}, "side", remaining)
                self.assertEqual(action.reads, expected)
        swapped = [dict(name="红色货箱", view="side"), dict(name="蓝色货箱", view="front")]
        controller = NativeJointExecution(task, Path("."), None, "joint",
            {**PRICES, "scoped_service_history": [{**scope, "fields": swapped}]})
        with self.assertRaisesRegex(ValueError, "Calibration field-view pairs differ"):
            controller.planned({"a": "front", "b": "side"}, "side", 120)

    def test_dynamic_scene_with_no_scoped_evidence_returns_to_native_controls(self):
        camera = Camera()
        camera.scene = {"catalog": {"scene_conditions": {"dynamic": True, "state_version": "live"}}}

        class NativeModel:
            calls = 0
            wall_seconds = 0

            def request(self, prompt, payload, images, attempt_limit=1):
                self.calls += 1
                if "this_request_scope" in payload:
                    raise AssertionError("Dynamic observations cannot enter the static scheduler")
                return dict(action=dict(type="submit"), records=[], report=dict(
                    outcome="accepted", records=[], summary="Native decision was allowed to finish"))

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            report, stats = run_joint(camera, TASK, directory, lambda *a, **k: None, 30,
                model=NativeModel(), trace=Timeline(directory/"timeline.jsonl"), mode="joint",
                prices={**PRICES, "local_terminal_report": True})
            self.assertEqual(report["outcome"], "accepted")
            self.assertEqual(stats["calls"], 1)

    def test_changed_scene_cannot_close_report_from_pending_reading(self):
        task = TASK.replace("最后停在侧面", "最后恢复起始朝向")
        camera = Camera()
        camera.scene = {"catalog": {"scene_conditions": {"state_version": "v1"}}}

        class ChangingModel:
            calls = 0
            wall_seconds = 0

            def request(self, prompt, payload, images, attempt_limit=1):
                self.calls += 1
                field, = payload["this_request_scope"]["open_for_reading"]
                camera.scene = {"catalog": {"scene_conditions": {"state_version": "v2"}}}
                return dict(action=dict(type="record"), records=[dict(object_id=field["field"],
                            evidence_image_id=field["evidence_image_id"], facts=dict(visible=False))])

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            trace = Timeline(directory/"timeline.jsonl")
            report, stats = run_joint(camera, task, directory, lambda *a, **k: None, 30,
                  model=ChangingModel(), trace=trace, mode="joint",
                  prices={**PRICES, "local_terminal_report": True})
            self.assertEqual(report["outcome"], "incomplete")
            self.assertEqual(report["records"], [])
            self.assertEqual(stats["calls"], 1)
            self.assertTrue(any(event["event"] == "joint_scene_invalidated"
                                for event in read_trace_rows(trace.path)[0]))

    def test_native_loop_defers_independent_read_for_either_confirmed_branch(self):
        task = ("正面是起始朝向。原地向左转40度为侧面。看看正面照片里有没有椅子。"
                "也看看侧面照片里有没有窗户。如果侧面有窗户，再检查侧面照片里有没有室内盆栽。"
                "如果侧面没有窗户，再检查侧面照片里有没有门。可以在等待时提前拍摄侧面照片。最后恢复起始朝向。")
        prices = {**PRICES, "cross_s": 24, "calibrated_return": True, "local_terminal_report": True,
                  "scoped_service_history": [
                      dict(fields=[dict(name="椅子", view="front"), dict(name=field, view="side")],
                           observations=[dict(seconds=cost, delivered=True) for _ in range(2)])
                      for field, cost in (("窗户", 60), ("室内盆栽", 4), ("门", 4))]}

        class BranchedModel:
            calls = 0
            wall_seconds = 0
            deadline_monotonic = float("inf")

            def __init__(self, gate):
                self.gate = gate
                self.scopes = []

            def request(self, prompt, payload, images, attempt_limit=1):
                self.calls += 1
                scope = payload["this_request_scope"]
                self.scopes.append(scope)
                return dict(action=dict(type="record"), records=[
                    dict(object_id=q["field"], evidence_image_id=q["evidence_image_id"],
                         facts=dict(visible=self.gate if q["field"] == "窗户" else True))
                    for q in scope["open_for_reading"]])

        for gate, expected in ((True, "室内盆栽"), (False, "门")):
            with self.subTest(gate=gate), TemporaryDirectory() as folder:
                directory = Path(folder)
                model = BranchedModel(gate)
                report, stats = run_joint(Camera(), task, directory, lambda *a, **k: None, 30,
                    model=model, trace=Timeline(directory/"timeline.jsonl"), mode="joint",
                    prices=prices, retain_pending_photo=True)
                self.assertEqual(report["outcome"], "accepted")
                self.assertEqual(stats["calls"], 2)
                first, second = model.scopes
                self.assertEqual([q["field"] for q in first["open_for_reading"]], ["窗户"])
                self.assertEqual({q["field"] for q in second["open_for_reading"]}, {"椅子", expected})
                self.assertIs(second["observed_facts"][0]["facts"]["visible"], gate)
                self.assertEqual({r["object_id"] for r in report["records"]}, {"椅子", "窗户", expected})
                current = next(q["evidence_image_id"] for q in second["open_for_reading"] if q["field"] == expected)
                self.assertEqual(first["open_for_reading"][0]["evidence_image_id"], current)

    def test_local_report_removes_only_a_request_with_no_new_readings(self):
        class ReportOnlyModel(ReplyModel):
            def __init__(self, camera, omit):
                super().__init__(camera, first_wait=camera.side_photo)
                self.omit = omit
                self.report_flags = []

            def request(self, prompt, payload, images, attempt_limit=1):
                scope = payload["this_request_scope"]
                self.report_flags.append(bool(scope.get("draft_report_if_ready") or scope.get("complete_after_boolean_results")))
                fields = scope["open_for_reading"]
                if [f["field"] for f in fields] == ["红色货箱"]:
                    return super().request(prompt, payload, images, attempt_limit)
                self.calls += 1
                self.requests.append((fields, images))
                if not fields:
                    return dict(action=dict(type="submit"), records=[], report=dict(
                        outcome="accepted", records=scope["observed_facts"], summary="actual facts"))
                if self.omit and len(fields) == 2:
                    self.omit = False
                    fields = fields[:1]
                return dict(action=dict(type="record"), records=[
                    dict(object_id=f["field"], facts=dict(visible=True),
                         evidence_image_id=f["evidence_image_id"]) for f in fields])

        for local_report, omit, calls in ((False, False, 3), (True, False, 2), (True, True, 3)):
            with self.subTest(local_report=local_report, omit=omit), TemporaryDirectory() as folder:
                d = Path(folder)
                camera = Camera()
                model = ReportOnlyModel(camera, omit)
                trace = Timeline(d/"timeline.jsonl")
                report, stats = run_joint(camera, TASK, d, lambda *a, **k: None, 150, model=model, trace=trace,
                    mode="joint", prices={**PRICES, "local_terminal_report": local_report},
                    retain_pending_photo=True)
                self.assertEqual(report["outcome"], "accepted")
                self.assertEqual(stats["calls"], calls)
                self.assertEqual(len(report["records"]), 3)
                self.assertEqual(sum(not fields for fields, _ in model.requests), int(not local_report))
                if local_report:
                    self.assertFalse(any(model.report_flags))

    def test_independent_grader_requires_previously_returned_native_fact(self):
        from hashlib import sha256
        from experiments.task_attack.runtime import append_json
        from research.flexible_scheduling.natural_frontier import discover
        from scripts.continuing_native_joint_execution import runtime_bindings

        task = ("正面是起始朝向。原地向左转40度为侧面。看看正面照片里有没有椅子。"
                "也看看侧面照片里有没有盆栽。如果侧面没有盆栽，再检查侧面照片里有没有窗户。"
                "最后恢复起始朝向。")
        plan = discover(task)
        poses = {"frontshot":"front", "sideshot":"side"}

        def finding(name, image, visible):
            return dict(object_id=name, evidence_image_id=image, facts=dict(visible=visible))

        a, b, c = finding("椅子","frontshot",False), finding("盆栽","sideshot",False), finding("窗户","sideshot",True)
        for detached_report, prior_return, valid in ((True, 10, False), (False, 25, False), (False, 10, True)):
            with self.subTest(detached_report=detached_report, prior_return=prior_return), TemporaryDirectory() as folder:
                ep = Path(folder)
                robot = ep/"private/robot"
                robot.mkdir(parents=True)
                hashes = []
                for photo in poses:
                    payload = photo.encode()
                    (robot/(photo+".jpg")).write_bytes(payload)
                    hashes.append(sha256(payload).hexdigest())
                log = robot/"model_calls.jsonl"
                base = dict(input=dict(recent_images=[dict(image_id="frontshot")], current_image_id="sideshot"),
                            model="gpt-6.1-terra",reasoning_effort="max",image_sha256=hashes)
                first = dict(action=dict(type="record"), records=[a] if detached_report else [a,b])
                if detached_report:
                    first["report"] = dict(records=[b])
                append_json(log, dict(**base,dispatched_monotonic_seconds=1,return_monotonic_seconds=prior_return,
                                      output=first))
                append_json(log, dict(**base,dispatched_monotonic_seconds=20,return_monotonic_seconds=30,
                                      output=dict(action=dict(type="submit"),records=[b,c],report=dict(records=[a,b,c]))))
                accepted,issues,_ = runtime_bindings(ep,plan,poses)
                self.assertEqual(("窗户","sideshot",True) in accepted,valid)
                self.assertEqual(bool(issues),not valid)

    def test_real_control_loop_orders_motion_and_reuses_bound_fields(self):
        camera=Camera()
        model=ReplyModel(camera,first_wait=camera.side)
        with TemporaryDirectory() as folder:
            d=Path(folder)
            trace=Timeline(d/"timeline.jsonl")
            report,stats=run_joint(camera,TASK,d,lambda *a,**k:None,150.,model=model,trace=trace,mode="joint",prices=PRICES)
            self.assertEqual(report["outcome"],"accepted")
            self.assertEqual(stats["calls"],2)
            self.assertAlmostEqual(camera.yaw,.4+math.radians(40))
            self.assertEqual([len(q) for q,_ in model.requests],[1,2])
            actual=report["records"][-1]["evidence_image_id"]
            self.assertEqual((d/(actual+".jpg")).read_bytes(),model.requests[-1][1][-1]["data"])
            events=read_trace_rows(trace.path)[0]
            self.assertEqual(sum(e["event"]=="joint_motion_during_request" for e in events),1)

    def test_captures_before_reply_and_adopts_exact_frame(self):
        camera=Camera()
        model=ReplyModel(camera,first_wait=camera.side_photo)
        with TemporaryDirectory() as folder:
            d=Path(folder)
            trace=Timeline(d/"timeline.jsonl")
            report,stats=run_joint(camera,TASK,d,lambda *a,**k:None,150.,model=model,trace=trace,
                                   mode="joint",prices=PRICES,retain_pending_photo=True)
            self.assertEqual(report["outcome"],"accepted")
            self.assertEqual(stats["calls"],2)
            self.assertEqual(camera.observations,2)
            events=read_trace_rows(trace.path)[0]
            capture=next(e for e in events if e["event"]=="joint_pending_capture")
            front=next(e for e in events if e["event"]=="joint_fact")
            self.assertLess(capture["monotonic_seconds"],front["monotonic_seconds"])
            side=[e for e in events if e["event"]=="joint_fact" and e["step"]==2]
            self.assertEqual(len(side),2)
            self.assertTrue(all(e["image_sha256"]==capture["image_sha256"] for e in side))

    def test_ordinary_reply_supplies_first_fact_and_prose_continuation(self):
        camera=Camera()

        class ProposingModel(ReplyModel):
            def request(self, prompt,payload,images,attempt_limit=1):
                if payload.get("native_reply_extension"):
                    self.calls+=1
                    finding=dict(object_id="红色货箱",facts=dict(visible=True),
                                 evidence_image_id=payload["current_image_id"],note="actual first source")
                    return dict(action=dict(type="move",goal={**camera.position,"yaw":2.4}),records=[finding],
                                continuation_work=dict(clauses=CLAUSES))
                return super().request(prompt,payload,images,attempt_limit)

        model=ProposingModel(camera,first_wait=camera.side)
        task="。".join([*CLAUSES[:2],"，".join(CLAUSES[2:4]),*CLAUSES[4:]])+"。"
        with TemporaryDirectory() as folder:
            d=Path(folder)
            trace=Timeline(d/"timeline.jsonl")
            report,stats=run_joint(camera,task,d,lambda *a,**k:None,150.,model=model,trace=trace,
                                   mode="joint",prices=PRICES,propose_work=True)
            self.assertEqual(report["outcome"],"accepted")
            self.assertEqual(stats["calls"],2)
            self.assertAlmostEqual(camera.yaw,.4+math.radians(40))
            trace_rows=read_trace_rows(trace.path)[0]
            event=next(e for e in trace_rows if e["event"]=="joint_continuation_admitted")
            self.assertEqual(event["adopted_facts"],[0])
            self.assertEqual([r["field"] for r in event["remaining"]],["蓝色货箱","白色货箱"])

    def test_split_readings_reuse_early_frame_and_submit_in_last_reply(self):
        camera=Camera()

        class SplitModel(ReplyModel):
            def request(self, prompt,payload,images,attempt_limit=1):
                scope=payload["this_request_scope"]
                asked=scope["open_for_reading"]
                if [f["field"] for f in asked]==["红色货箱"]:
                    return super().request(prompt,payload,images,attempt_limit)
                self.calls+=1
                self.requests.append((asked,images))
                field,=asked
                item=dict(object_id=field["field"],facts=dict(visible=field["field"]!="白色货箱"),
                          evidence_image_id=field["evidence_image_id"])
                if scope.get("complete_after_boolean_results"):
                    return dict(action=dict(type="submit"),records=[item],
                                report=dict(outcome="accepted",records=scope["observed_facts"]+[item]))
                return dict(action=dict(type="record"),records=[item])

        model=SplitModel(camera,first_wait=camera.side_photo)
        with TemporaryDirectory() as folder:
            d=Path(folder)
            trace=Timeline(d/"timeline.jsonl")
            report,stats=run_joint(camera,TASK,d,lambda *a,**k:None,150.,model=model,trace=trace,
                                   mode="joint",prices={**PRICES,"same_s":68},retain_pending_photo=True)
            self.assertEqual(report["outcome"],"accepted")
            self.assertEqual(stats["calls"],3)
            sources=[r["evidence_image_id"] for r in report["records"] if r["object_id"]!="红色货箱"]
            self.assertEqual(sources,["onboard_0002","onboard_0002"])
            reference=(d/"onboard_0002.jpg").read_bytes()
            self.assertEqual([b["data"] for b in model.requests[-1][1]],[reference])

    def test_result_dependent_report_is_used_only_when_no_work_remains(self):
        task=TASK.replace("如果正面有红色货箱","如果侧面有蓝色货箱")
        for blue in (False,True):
            with self.subTest(blue_visible=blue), TemporaryDirectory() as folder:
                camera=Camera()
                fixture=self

                class DraftModel(ReplyModel):
                    def request(self, prompt,payload,images,attempt_limit=1):
                        scope=payload["this_request_scope"]
                        field,=scope["open_for_reading"]
                        name=field["field"]
                        if name=="红色货箱":
                            return super().request(prompt,payload,images,attempt_limit)
                        self.calls+=1
                        item=dict(object_id=name,facts=dict(visible=blue if name=="蓝色货箱" else False),
                                  evidence_image_id=field["evidence_image_id"])
                        draft=dict(outcome="accepted",records=scope["observed_facts"]+[item])
                        if name=="蓝色货箱":
                            fixture.assertTrue(scope["draft_report_if_ready"])
                            fixture.assertNotIn("submit_if_findings",scope)
                            return dict(action=dict(type="record"),records=[item],provisional_report=draft)
                        fixture.assertTrue(blue)
                        return dict(action=dict(type="submit"),records=[item],report=draft)

                model=DraftModel(camera,first_wait=camera.side_photo)
                d=Path(folder)
                trace=Timeline(d/"timeline.jsonl")
                report,stats=run_joint(camera,task,d,lambda *a,**k:None,150.,model=model,
                                       trace=trace,mode="joint",prices=PRICES,retain_pending_photo=True)
                self.assertEqual(report["outcome"],"accepted")
                self.assertEqual(stats["calls"],3 if blue else 2)

    def test_terminal_rewrite_submits_only_after_measured_arrival(self):
        task = TASK.replace("最后停在侧面", "最后停在正面")

        class ReturnCamera(Camera):
            def __init__(self, wrong_pose):
                super().__init__()
                self.returned = Event()
                self.wrong_pose = wrong_pose

            def move(self, goal):
                if math.isclose(goal["yaw"], .4):
                    if self.wrong_pose:
                        self.wrong_pose = False
                        return dict(position=self.position, yaw=self.yaw)
                return super().move(goal)

        class TerminalReply(ReplyModel):
            def request(self, prompt, payload, images, attempt_limit=1):
                scope = payload["this_request_scope"]
                allowed = scope["open_for_reading"]
                if [q["field"] for q in allowed] == ["红色货箱"]:
                    return super().request(prompt, payload, images, attempt_limit)
                self.calls += 1
                self.requests.append((allowed, images))
                if not allowed:
                    return dict(action=dict(type="submit"), records=[], report=dict(
                        outcome="accepted", records=scope["observed_facts"], summary="actual return"))
                if not self.camera.returned.wait(2):
                    raise RuntimeError("Return did not start during the authorized reading")
                rows = [dict(object_id=q["field"], facts=dict(visible=True),
                             evidence_image_id=q["evidence_image_id"]) for q in allowed]
                reply = dict(action=dict(type="record"), records=rows)
                if scope.get("draft_report_if_ready"):
                    reply["provisional_report"] = dict(outcome="accepted", records=scope["observed_facts"] + rows)
                return reply

        for rewrite, wrong_pose in ((False, False), (True, False), (True, True)):
            with self.subTest(rewrite=rewrite, wrong_pose=wrong_pose), TemporaryDirectory() as folder:
                camera = ReturnCamera(wrong_pose)
                model = TerminalReply(camera, first_wait=camera.side_photo)
                d = Path(folder)
                class ReturnTrace(Timeline):
                    def event(self, kind, step, **details):
                        super().event(kind, step, **details)
                        if kind == "joint_capture_not_scheduled" and details["destination"] == "front":
                            camera.returned.set()

                trace = ReturnTrace(d/"timeline.jsonl")
                report, stats = run_joint(
                    camera, task, d, lambda *a, **k: None, 150., model=model, trace=trace, mode="joint",
                    prices={**PRICES, "calibrated_return": True, "terminal_rewrite": rewrite},
                    retain_pending_photo=True)
                self.assertEqual(report["outcome"], "accepted")
                self.assertEqual(stats["calls"], 2 if rewrite and not wrong_pose else 3)
                self.assertAlmostEqual(camera.yaw, .4)
                events = [row["event"] for row in read_trace_rows(trace.path)[0]]
                if rewrite and not wrong_pose:
                    self.assertLess(events.index("joint_terminal_rewrite_arrived"),
                                    events.index("joint_terminal_rewrite_committed"))
                    self.assertEqual(camera.observations, 2)
                else:
                    self.assertNotIn("joint_terminal_rewrite_committed", events)
                self.assertEqual(events.count("joint_pending_capture"), 1)

    def test_unverified_return_blocks_capture_at_a_conditionally_forbidden_view(self):
        task = ("正面是起始朝向。原地从起始朝向向左转90度为左侧。"
                "原地从起始朝向向右转90度为右侧。看看正面照片里有没有椅子。"
                "也看看左侧照片里有没有窗户。如果左侧有窗户，再看看右侧照片里有没有电视。"
                "可以在等待时提前拍摄左侧照片。不可以在等待时提前拍摄右侧照片。"
                "最后恢复起始朝向。")

        class MisalignedCamera(Camera):
            def move(self, goal):
                if math.isclose(goal["yaw"], .4):
                    goal = {**goal, "yaw": .4-math.pi/2}
                return super().move(goal)

        with TemporaryDirectory() as folder:
            camera = MisalignedCamera()
            rejected = Event()
            directory = Path(folder)

            class MotionTrace(Timeline):
                def event(self, kind, step, **details):
                    super().event(kind, step, **details)
                    if kind == "joint_capture_withheld_after_unverified_motion":
                        rejected.set()

            class UnknownWindow(ReplyModel):
                def request(self, prompt, packet, images, attempt_limit=1):
                    self.calls += 1
                    ask, = packet["this_request_scope"]["open_for_reading"]
                    self.requests.append(ask["field"])
                    if ask["field"] == "椅子" and self.first_wait.wait(2):
                        return dict(action=dict(type="record"), records=[dict(
                            object_id="椅子", evidence_image_id=ask["evidence_image_id"], facts=dict(visible=True))])
                    if ask["field"] == "窗户" and rejected.wait(2):
                        return dict(action=dict(type="record"), records=[])
                    raise ValueError("The requested read or motion did not match the controlled case")

            prices = {**PRICES, "travel_s": [[0, 1, 1], [1, 0, 2], [1, 2, 0]],
                      "calibrated_return": True, "terminal_rewrite": True, "local_terminal_report": True}
            model = UnknownWindow(camera, first_wait=camera.side_photo)
            report, stats = run_joint(camera, task, directory, lambda *a, **k:None, 10,
                model=model, trace=MotionTrace(directory/"timeline.jsonl"), mode="joint", prices=prices,
                retain_pending_photo=True)
            self.assertEqual(report["outcome"], "incomplete")
            self.assertEqual([row["object_id"] for row in report["records"]], ["椅子"])
            self.assertEqual(model.requests, ["椅子", "窗户"])
            self.assertEqual(stats["calls"], 2)
            self.assertEqual(camera.observations, 2)
            self.assertAlmostEqual(camera.yaw, .4-math.pi/2)

    def test_verified_final_move_needs_no_photo_when_all_readings_are_closed(self):
        task = ("正面是起始朝向。原地从起始朝向向左转90度为左侧。"
                "原地从起始朝向向右转90度为右侧。看看正面照片里有没有椅子。"
                "也看看左侧照片里有没有窗户。可以在等待时提前拍摄左侧照片。"
                "不可以在等待时提前拍摄右侧照片。最后停在右侧。")

        class FinalCamera(Camera):
            def __init__(self):
                super().__init__()
                self.final_observations = 0

            def observe(self):
                if math.isclose(self.yaw, .4-math.pi/2):
                    self.final_observations += 1
                return super().observe()

        class MeasuredReply(ReplyModel):
            def request(self, prompt, packet, images, attempt_limit=1):
                self.calls += 1
                scope = packet["this_request_scope"]
                readings = scope["open_for_reading"]
                self.requests.append([ask["field"] for ask in readings])
                if not readings:
                    return dict(action=dict(type="submit"), records=[], report=dict(
                        outcome="accepted", records=scope["observed_facts"]))
                ask, = readings
                if ask["field"] == "椅子" and not self.first_wait.wait(2):
                    raise ValueError("Expected an authorized image during the first request")
                return dict(action=dict(type="record"), records=[dict(object_id=ask["field"],
                    evidence_image_id=ask["evidence_image_id"], facts=dict(visible=True))])

        for mode in ("joint", "generic"):
            for local_closure in (False, True):
                with self.subTest(mode=mode, local_closure=local_closure), TemporaryDirectory() as folder:
                    camera = FinalCamera()
                    directory = Path(folder)
                    model = MeasuredReply(camera, first_wait=camera.side_photo)
                    prices = {**PRICES, "travel_s": [[0, 1, 1], [1, 0, 2], [1, 2, 0]],
                              "calibrated_return": True, "local_terminal_report": local_closure}
                    report, stats = run_joint(camera, task, directory, lambda *a, **k:None, 10,
                        model=model, trace=Timeline(directory/"timeline.jsonl"), mode=mode, prices=prices,
                        retain_pending_photo=True)
                    self.assertEqual(report["outcome"], "accepted")
                    self.assertEqual({row["object_id"] for row in report["records"]}, {"椅子", "窗户"})
                    self.assertAlmostEqual(camera.yaw, .4-math.pi/2)
                    self.assertEqual(stats["calls"], 2 if local_closure else 3)
                    self.assertEqual(camera.final_observations, 0 if local_closure else 1)
                    self.assertEqual(camera.observations, 3 if local_closure else 4)

    def test_held_departure_uses_causal_service_cost_and_scene_version(self):
        task = TASK.replace("最后停在侧面", "最后停在正面")
        for duration, expected in ((.6, False), (7., True)):
            with self.subTest(duration=duration), TemporaryDirectory() as folder:
                d = Path(folder)
                backend = Camera()
                backend.scene = {"catalog": {"scene_conditions": {"state_version": "v1"}}}
                trace = Timeline(d/"timeline.jsonl")
                camera = PendingCamera(backend, trace, d)
                _, pose = backend.observe()
                prices = {**PRICES, "calibrated_return": True, "held_departure": True,
                          "request_history": {"single": [
                              dict(phase="initial", seconds=duration, delivered=True, correct=True),
                              dict(phase="initial", seconds=duration+.1, delivered=True, correct=True)]}}
                controller = NativeJointExecution(task, d, trace, "joint", prices, camera=camera)
                controller.anchor = pose
                controller.scene = ("v1",)
                camera.pending = (*backend.observe(), "v1")
                started = monotonic()-.2
                got = controller.prepare_departure({"front": "front"}, "front", "side",
                                                   "single", 120, started, 1)
                self.assertEqual(bool(got), expected)
                camera.pending = (*backend.observe(), "wrong-version")
                self.assertIsNone(controller.prepare_departure({"front": "front"}, "front", "side",
                                                               "single", 120, started, 1))

    def test_partial_held_picture_batch_reuses_frame_for_one_missing_field(self):
        task = TASK.replace("最后停在侧面", "最后恢复起始朝向")

        class HeldCamera(Camera):
            def __init__(self):
                super().__init__()
                self.returned = Event()
                self.side_visits = 0

            def move(self, goal):
                pose = super().move(goal)
                if math.isclose(goal["yaw"], .4):
                    self.returned.set()
                else:
                    self.side_visits += 1
                return pose

        class PartialModel:
            calls = 0
            wall_seconds = 0
            deadline_monotonic = float("inf")

            def __init__(self):
                self.requests = []

            def request(self, prompt, payload, images, attempt_limit=1):
                self.calls += 1
                asks = payload["this_request_scope"]["open_for_reading"]
                self.requests.append((asks, images))
                if self.calls == 1:
                    if not camera.returned.wait(2):
                        raise RuntimeError("Held departure did not finish while the first question was open")
                elif self.calls == 2:
                    asks = asks[:1]
                return dict(action=dict(type="record"), records=[dict(object_id=q["field"],
                    evidence_image_id=q["evidence_image_id"], facts=dict(visible=True)) for q in asks])

        camera = HeldCamera()
        model = PartialModel()
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            trace = Timeline(directory/"timeline.jsonl")
            report, stats = run_joint(camera, task, directory, lambda *a, **k: None, 120.,
                 model=model, trace=trace, mode="joint", retain_pending_photo=True,
                 prices={**PRICES, "calibrated_return": True, "held_departure": True,
                         "local_terminal_report": True, "same_s": 2,
                         "request_history": {"single": [
                              dict(phase="initial", seconds=v, delivered=True, correct=True) for v in (7,8)]}})
            self.assertEqual(report["outcome"], "accepted")
            self.assertEqual(stats["calls"], 3)
            self.assertEqual([len(asks) for asks, _ in model.requests], [1,2,1])
            merged, retry = model.requests[1:]
            self.assertEqual(retry[0], merged[0][1:])
            self.assertEqual(retry[1][0]["data"], merged[1][0]["data"])
            self.assertEqual(camera.side_visits, 1)
            self.assertEqual(len({r["evidence_image_id"] for r in report["records"]}), 2)
            events = {row["event"] for row in read_trace_rows(trace.path)[0]}
            self.assertIn("joint_held_departure_single_retry", events)
            self.assertNotIn("joint_held_departure_revisit_required", events)

    def test_pending_photo_is_durable_when_request_fails_before_next_observation(self):
        camera=Camera()

        class DisconnectedModel(ReplyModel):
            def request(self, prompt,payload,images,attempt_limit=1):
                super().request(prompt,payload,images,attempt_limit)
                raise RuntimeError("Recorded request failed before a next decision")

        with TemporaryDirectory() as folder:
            d=Path(folder)
            trace=Timeline(d/"timeline.jsonl")
            model=DisconnectedModel(camera,first_wait=camera.side_photo)
            with self.assertRaisesRegex(RuntimeError,"Recorded request failed"):
                run_joint(camera,TASK,d,lambda *a,**k:None,150.,model=model,trace=trace,
                          mode="joint",prices=PRICES,retain_pending_photo=True)
            self.assertFalse((d/"onboard_0002.jpg").exists())
            capture=next(e for e in read_trace_rows(trace.path)[0] if e["event"]=="joint_pending_capture")
            source=d/capture["preserved_file"]
            self.assertTrue(source.is_file())
            self.assertTrue(source.with_suffix(".json").is_file())
            from hashlib import sha256
            self.assertEqual(sha256(source.read_bytes()).hexdigest(),capture["image_sha256"])


if __name__=="__main__":
    unittest.main()
