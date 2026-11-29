"""Measure the first ordinary reply for a named inspection on one sealed real frame."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.flexible_execution.revision_audit import digest, read
from experiments.flexible_execution.timeline import Timeline, read_trace_rows
from experiments.task_attack.model import ModelAttemptLimitExceeded
from experiments.task_attack.records import facts, object_id
from research.flexible_scheduling.native_joint_execution import run_joint
from scripts.continuing_crossworld_views import assert_snapshot
from scripts.flexed_last_read_probe import probe_signature, run
from scripts.flexed_named_scope_replay import TASKS, hydrate
from scripts.flexed_report_permission_replay import RecordedCamera


ROOT = Path("outputs/continuing/flexed-named-scope-probe-dev01")
EPISODE = ROOT / "ordinary-first" / "shared"
RECEIPT = EPISODE.with_suffix(".receipt.json")
SOURCE = "cracks-prim"


class FrozenObservation(RecordedCamera):
    def __init__(self, frame, source_packet):
        super().__init__([frame])
        self.scene["catalog"]["scene_conditions"] = source_packet["scene_conditions"]
        self.geometry = source_packet["geometry"]

    def evidence_scene_epoch(self):
        return "sealed-one-observation"

    def observe(self):
        return self.frames[0], self.geometry


class FirstRequest:
    calls = 0
    wall_seconds = 0.

    def request(self, prompt, packet, images):
        self.prompt = prompt
        self.packet = {**packet, "execution_clock": dict(elapsed_seconds=0., remaining_seconds=120.)}
        self.image, = images
        raise ModelAttemptLimitExceeded("Frozen request before transport")


def configure():
    original, _, frames, _ = hydrate(SOURCE)
    frame = frames[0]
    requests = []
    for mode in ("joint", "generic", "common-serial"):
        request = FirstRequest()
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            run_joint(FrozenObservation(frame, original["input"]), TASKS[0], directory,
                      lambda *args, **kwargs: None, 120, model=request,
                      trace=Timeline(directory / "trace.jsonl"), mode=mode, prices={})
        requests.append((request.prompt, request.packet, request.image))
    if not all(item == requests[0] for item in requests):
        raise ValueError("The shared ordinary requests differ")
    prompt, packet, image = requests[0]
    fingerprint = sha256(image["data"]).hexdigest()
    if (fingerprint != frame["sha256"] or packet["named_inspection"]["source_bound_records"]
            or "read_now" in packet["named_inspection"] or packet["records"] or packet["recent_images"]):
        raise ValueError("The ordinary admission request has unexpected evidence")
    ROOT.mkdir(parents=True, exist_ok=True)
    reg = dict(input=packet, source=SOURCE, model="gpt-6.1-terra", reasoning_effort="max",
               prompt_sha256=sha256(prompt.encode()).hexdigest(), image_sha256=[fingerprint],
               script_sha256=digest(Path(__file__)), max_sends=1, image_label=image["label"],
               role="One shared ordinary reply on an exposed frame. No whole-task or speed comparison.",
               possible_observations=["complete", "eligible-residual", "missing-or-wrong-attestation", "no-reply"])
    assert_snapshot(ROOT / "registration.json", reg)
    return prompt, packet, image


def grade():
    receipt = read(RECEIPT)
    if receipt["sends"] not in (0, 1) or receipt["files"] != probe_signature(EPISODE):
        raise ValueError("The source receipt or send limit differs")
    result = dict(sends=receipt["sends"], error=receipt["error"], status="no-reply", model_service_s=None,
                  strict_new_whole_task=False, receipt_sha256=digest(RECEIPT))
    if receipt["sends"]:
        call, = read_trace_rows(EPISODE / "model_calls.jsonl")[0]
        ledger, = read_trace_rows(EPISODE / "sends.jsonl")[0]
        reg = read(ROOT / "registration.json")
        if (call["input"] != reg["input"] or call["image_sha256"] != reg["image_sha256"]
                or call["instructions_sha256"] != reg["prompt_sha256"] or call["model"] != reg["model"]
                or call["reasoning_effort"] != reg["reasoning_effort"]
                or call["logical_job_attempt"] != ledger["reservation"] or ledger["image_sha256"] != reg["image_sha256"]):
            raise ValueError("The sealed request differs from the shared registration")
        result["model_service_s"] = call["return_monotonic_seconds"] - call["dispatched_monotonic_seconds"]
        reply = call.get("output")
        if isinstance(reply, dict):
            _, expected, _, _ = hydrate(SOURCE)
            image_id = call["input"]["current_image_id"]
            declarations = reply.get("named_scope_sources", [])
            qualified = {key for key in expected if isinstance(declarations, list)
                         and any(d == dict(object_id=key, field="cracked", evidence_image_id=image_id)
                                 for d in declarations)}
            rows = reply.get("records", [])
            rows = rows if isinstance(rows, list) else []
            action = reply.get("action") or {}
            if action.get("type") == "submit" and isinstance(reply.get("report"), dict):
                final_rows = reply["report"].get("records")
                if isinstance(final_rows, list):
                    rows = [*rows, *final_rows]
            values, invalid_rows = set(), 0
            for row in rows:
                key = object_id(row)
                value = facts(row).get("cracked") if isinstance(row, dict) else None
                if (type(key) is str and key in expected and row.get("evidence_image_id") == image_id
                        and type(value) is bool and value == expected[key][1]):
                    values.add(key)
                else:
                    invalid_rows += 1
            if qualified == expected.keys() and values == expected.keys() and not invalid_rows:
                status = "complete"
            elif qualified == expected.keys() and not values and not rows:
                status = "eligible-residual"
            else:
                status = "missing-or-wrong-attestation"
            result.update(status=status, correctly_declared=sorted(qualified), correct_arguments=sorted(values),
                          action=action.get("type"), invalid_rows=invalid_rows)
    assert_snapshot(ROOT / "summary.json", result)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("status", "run", "grade"))
    args = parser.parse_args()
    prompt, packet, image = configure()
    if args.mode == "status":
        print(dict(max_sends=1, settled=RECEIPT.is_file(), same_request_across_methods=True))
        return
    if args.mode == "run":
        run(packet, image, episode=EPISODE, instructions=prompt)
    grade()


if __name__ == "__main__":
    main()
