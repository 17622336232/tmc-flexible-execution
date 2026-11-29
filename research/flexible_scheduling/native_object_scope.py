"""Bound a finite inspection to objects grounded in ordinary native replies."""
from contextlib import nullcontext
from hashlib import sha256
from math import isfinite
import re
from time import monotonic

from experiments.flexible_execution.adapters.original_controller import upstream
from experiments.task_attack.model import observation_attachment
from experiments.task_attack.records import facts, object_id


_ID = r"[A-Z]+-[0-9]+"
_ROSTER = rf"{_ID}(?:\s*(?:、|，|,|和|及)\s*{_ID})*"
_CLOSED_REQUEST = re.compile(
    rf"(?:请)?(?:只检查|仅巡检|仅检查)\s*(?:编号为\s*)?(?P<objects>{_ROSTER})"
    r"\s*(?:的)?(?P<surface>设备正面外壳|货位)\s*[，,]\s*"
    r"(?:逐台|逐个|逐一|分别)(?:报告|说明)(?P<question>是否有裂纹|红色货箱数量)"
    r"(?:并保留图像证据|并附实拍照片|并附图)。?"
)
_FIELDS = {
    ("设备正面外壳", "是否有裂纹"): ("cracked", bool),
    ("货位", "红色货箱数量"): ("box_count", int),
}
_REPLY_INSTRUCTION = (
    "\nWhen named_inspection is present, keep the ordinary action and records. For every "
    "listed object whose own printed identifier you can read and whose requested surface "
    "or contents are sufficiently visible in the same attached image, optionally add "
    "named_scope_sources as an array of {object_id, field, evidence_image_id} entries. "
    "The list is an observation, never an echo of the task, memory or records. An estimated "
    "identity, a cropped surface or an unreadable image does not qualify. Give actual "
    "findings in the ordinary records; omit unknown findings instead of guessing. "
    "box_count means the number of red boxes. When named_inspection.read_now is present, "
    "answer only those entries using their specified attached image. Return a record "
    "action with actual findings and repeat the evidence entries you can confirm."
)


def named_scope(task):
    """Recognize explicit closed rosters without presuming open-area coverage."""
    match = _CLOSED_REQUEST.fullmatch(task.strip())
    if match is None:
        return None
    capability = _FIELDS.get((match["surface"], match["question"]))
    roster = tuple(re.findall(_ID, match["objects"]))
    if capability is None or len(roster) != len(set(roster)):
        return None
    return roster, *capability


def pair_is_worth_reading(prices, remaining_seconds):
    """Compare one paired read with the priced two-read continuation."""
    if not isinstance(prices, dict):
        return False
    costs = [prices.get(k) for k in ("pair_seconds", "recovery_seconds", "separate_seconds")]
    if not all(type(x) in (int, float) and isfinite(x) and x >= 0 for x in costs):
        return False
    pair, recovery, separate = costs
    return 0 < pair and pair + recovery < min(separate, remaining_seconds)


def inspection_scene_version(backend):
    conditions = backend.scene.get("catalog", {}).get("scene_conditions", {})
    if conditions.get("dynamic"):
        return None
    provider = getattr(backend, "evidence_scene_epoch", None)
    declared = conditions.get("state_version")
    if provider is None:
        return declared
    live = provider()
    return (declared, live) if live is not None else None


class NativeObjectScope:
    def __init__(self, scope, backend, mode, prices):
        self.roster, self.field, self.field_type = scope
        self.backend = backend
        self.scene_version = self.version()
        self.mode = mode
        self.prices = prices.get("named_scope_pair")
        self.instructions = upstream().SYSTEM + _REPLY_INSTRUCTION
        self.rows = {}
        self.conflicts = set()
        self.tried = set()
        self.intervened = False

    def version(self):
        return inspection_scene_version(self.backend)

    def current(self):
        return self.scene_version is not None and self.scene_version == self.version()

    def available(self, reply, attachments, allowed):
        sightings = reply.get("named_scope_sources")
        if not self.current() or not isinstance(sightings, list):
            return set()
        return {
            (item["object_id"], item["evidence_image_id"])
            for item in sightings
            if isinstance(item, dict) and type(item.get("object_id")) is str
            and item["object_id"] in allowed and item.get("field") == self.field
            and type(item.get("evidence_image_id")) is str and item["evidence_image_id"] in attachments
        }

    def adopt(self, reply, attachments, allowed, trace, step):
        sightings = self.available(reply, attachments, allowed)
        records = reply.get("records")
        records = list(records) if isinstance(records, list) else []
        report = reply.get("report")
        if ((reply.get("action") or {}).get("type") == "submit" and isinstance(report, dict)
                and isinstance(report.get("records"), list)):
            records.extend(report["records"])
        for row in records:
            if not isinstance(row, dict):
                continue
            identity, image = object_id(row), row.get("evidence_image_id")
            value = facts(row).get(self.field)
            if (type(identity) is not str or type(image) is not str or (identity, image) not in sightings
                    or type(value) is not self.field_type or (type(value) is int and value < 0)):
                continue
            earlier = self.rows.get(identity)
            if earlier is not None and earlier["facts"][self.field] != value:
                self.conflicts.add(identity)
                self.rows.pop(identity)
            if identity not in self.conflicts and identity not in self.rows:
                self.rows[identity] = dict(object_id=identity, facts={self.field: value}, evidence_image_id=image)
                if trace:
                    trace.event("named_scope_evidence_adopted", step, object_id=identity,
                                field=self.field, image_id=image, image_sha256=attachments[image])
        return sightings

    def report(self, outcome):
        records = [self.rows[key] for key in self.roster if key in self.rows] if self.current() else []
        return dict(outcome=outcome, records=records, summary={
            "accepted": "已核实指定对象并附实拍来源。",
            "incomplete": "指定对象仍有未核实的项目。",
            "refused": "本次未能按要求完成巡检。",
        }[outcome])

    def native_report_rows(self, report):
        """Keep a normal complete submission eligible for the independent grader."""
        rows = report["records"]
        if len(rows) != len(self.roster) or {object_id(row) for row in rows} != set(self.roster):
            return None
        for row in rows:
            value = facts(row).get(self.field)
            if (set(facts(row)) != {self.field} or type(value) is not self.field_type
                    or (type(value) is int and value < 0)):
                return None
        return rows

    def fitting_report(self, report, records, step):
        if report["outcome"] != "accepted":
            return None
        if self.current() and not self.conflicts:
            if self.rows.keys() == set(self.roster):
                return None
            if not self.intervened and self.native_report_rows(report) is not None:
                return None
        return "Some requested objects still lack a consistent named finding."

    def visible_report(self, report):
        if (report["outcome"] == "accepted" and not self.intervened
                and self.rows.keys() != set(self.roster)):
            return report
        return self.report(report["outcome"])

    def decide(self, model, payload, images, *, execute, trace, step, image_sha256):
        current = payload["current_image_id"]
        image_ids = [item["image_id"] for item in payload["recent_images"]] + [current]
        attached = {key: sha256(item["data"]).hexdigest() for key, item in zip(image_ids, images)}
        packet = {**payload, "named_inspection": dict(
            objects=list(self.roster), field=self.field, source_bound_records=self.report("incomplete")["records"])}
        interval = trace.measure("model_request", step, image_id=current, image_sha256=image_sha256) if trace else nullcontext()
        with interval:
            decision = model.request(self.instructions, packet, images)
        if not isinstance(decision, dict) or not isinstance(decision.get("action"), dict):
            return decision, None

        sightings = self.adopt(decision, attached, self.roster, trace, step)
        remaining = tuple(key for key in self.roster if key not in self.rows)
        action = decision["action"].get("type")
        ordinary_action = action in ("move", "approach", "record", "observe")
        source_hash = attached[current]
        attempt = (source_hash, remaining)
        if (self.mode in ("joint", "generic") and ordinary_action
                and len(remaining) == 2 and not self.conflicts and attempt not in self.tried
                and all((key, current) in sightings for key in remaining)):
            available_s = model.deadline_monotonic - monotonic()
            if pair_is_worth_reading(self.prices, available_s):
                self.tried.add(attempt)
                self.intervened = True
                asks = [dict(object_id=key, field=self.field, evidence_image_id=current) for key in remaining]
                clock = packet["execution_clock"]
                continuation = {**packet, "recent_images": [], "records": list(self.rows.values()),
                                "execution_clock": dict(remaining_seconds=available_s, elapsed_seconds=
                                    clock["elapsed_seconds"] + max(0., clock["remaining_seconds"] - available_s)),
                                "named_inspection": {**packet["named_inspection"], "read_now": asks}}
                if trace:
                    trace.event("named_scope_schedule_changed", step, image_id=current, displaced_action=action,
                                requests=asks, assumed_cost=self.prices)
                interval = trace.measure("model_request", step, image_id=current, purpose="named_scope_pair",
                                         image_sha256=source_hash) if trace else nullcontext()
                from uav_bridge.responses_transport import TransportError
                try:
                    with interval:
                        paired = model.request(self.instructions, continuation,
                            [observation_attachment(current, images[-1]["data"], current=True)], attempt_limit=1)
                except TransportError as error:
                    if error.code != "timeout":
                        raise
                    paired = None
                    if trace:
                        trace.event("named_scope_pair_timeout", step, retained_action=action)
                if (isinstance(paired, dict) and isinstance(paired.get("action"), dict)
                        and paired["action"].get("type") == "record"):
                    self.adopt(paired, {current: source_hash}, remaining, trace, step)

        if ordinary_action and self.current() and self.rows.keys() == set(self.roster):
            self.intervened = True
            decision = {**decision, "action": dict(type="submit"), "report": self.report("accepted")}
        return decision, None
