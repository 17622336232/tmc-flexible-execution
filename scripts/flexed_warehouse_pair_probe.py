"""Try a single native continuation at a sealed warehouse decision point."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.flexible_execution.request_budget import RequestBudget
from experiments.flexible_execution.revision_audit import digest, read
from experiments.flexible_execution.timeline import Timeline, read_trace_rows
from experiments.task_attack.model import ModelClient, observation_attachment
from research.flexible_scheduling.native_continuation import proposal_plan
from research.flexible_scheduling.native_joint_execution import NativeJointExecution
from research.flexible_scheduling.natural_frontier import released
from scripts.continuing_crossworld_views import assert_snapshot
from scripts.continuing_native_joint_execution import evidence_claims, signature
from scripts.flexed_last_read_probe import probe_signature, run
from scripts.flexed_partial_reply_audit import ARCHIVES, WAREHOUSE, open_sealed, warehouse_evidence


FAILED = ARCHIVES / "flexed-warehouse-pair-dev11"
ROOT = ARCHIVES / "flexed-warehouse-pair-dev12"
EPISODE = ROOT / "green-and-white" / "joint"
RECEIPT = EPISODE.with_suffix(".receipt.json")


class OneReply:
    def __init__(self, reply=None):
        self.reply = reply
        self.calls = 0

    def request(self, prompt, packet, images, attempt_limit=1):
        self.calls += 1
        if self.calls != 1 or attempt_limit != 1:
            raise ValueError("The residual task requires exactly one scoped dispatch")
        self.prompt, self.packet, self.images = prompt, packet, list(images)
        return self.reply if self.reply is not None else dict(action=dict(type="record"), records=[])


def replay(archive, case, mode, pair_price, model):
    red, blue, next_call, _ = archive["calls"]
    context = next_call["input"]
    photo = context["current_image_id"]
    path = archive["robot"] / (photo + ".jpg")
    image = observation_attachment(photo,path.read_bytes(),current=True)
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        trace = Timeline(directory/"timeline.jsonl")
        prices = {**case["prices"], "same_s": pair_price, "request_history": {},
                  "cross_enabled": False, "local_terminal_report": True}
        controller = NativeJointExecution(case["instruction"], directory, trace, mode, prices)
        red_photo = red["input"]["current_image_id"]
        controller.observer.plan = proposal_plan(case["instruction"], red["output"], {red_photo:"front"})
        controller.anchor = red["input"]["geometry"]
        controller.enabled = controller.has_measured_viewpoints(controller.observer.plan)
        if not controller.enabled:
            raise ValueError("Ordinary archived replies could not bootstrap the scoped task")
        for call in (red, blue):
            previous = call["input"]["current_image_id"]
            frame = archive["robot"] / (previous + ".jpg")
            controller.photos[previous] = (archive["views"][previous], digest(frame))
            permitted = {i:previous for i in released(controller.observer.plan, controller.observer.prior)
                         if "front" in controller.observer.plan.fields[i].views}
            chosen = {index:image_id for index,image_id in permitted.items()
                      if controller.observer.plan.fields[index].name in
                      {row["object_id"] for row in call["output"]["records"]}}
            controller.bind(call["output"], chosen, call["logical_job_attempt"])
        if list(controller.records.values()) != context["this_request_scope"]["observed_facts"]:
            raise ValueError("The real prefix facts differ from the corresponding archived replies")
        if context["recent_images"]:
            raise ValueError("The original observation unexpectedly used recent attachments")

        def no_motion(_):
            raise ValueError("The archived final pose should already be verified")

        decision, _ = controller.decide(model, context, [image], execute=no_motion, trace=trace,
                                        step=3, image_sha256=digest(path))
        return decision, controller.local_report()


def registration():
    archive = open_sealed(*WAREHOUSE)
    clock = warehouse_evidence(archive)
    case, = (case for case in read(ARCHIVES/WAREHOUSE[0]/"registration.json")["cases"]
             if case["id"] == WAREHOUSE[1])
    price = round(clock["maximum_replacement_service_for_20pct"], 2)
    joint, generic = OneReply(), OneReply()
    for mode, model in (("joint",joint), ("generic",generic)):
        replay(archive, case, mode, price, model)
    scope = joint.packet["this_request_scope"]
    expected = set(clock["fields"])
    digest_images = [sha256(image["data"]).hexdigest() for image in joint.images]
    if (joint.packet != generic.packet or joint.prompt != generic.prompt or joint.images != generic.images
            or digest_images != [clock["photo_sha256"]]
            or {r["field"] for r in scope["open_for_reading"]} != expected
            or {r["evidence_image_id"] for r in scope["open_for_reading"]} != {joint.packet["current_image_id"]}):
        raise ValueError("The equal-information policies and their attachment scope must match")
    reg = dict(input=joint.packet, source_sha256=digest_images, code_sha256=digest(Path(__file__)),
               native_controller_sha256=digest(Path("research/flexible_scheduling/native_joint_execution.py")),
               prompt_sha256=sha256(joint.prompt.encode()).hexdigest(), max_sends=1,
               image_labels=[image["label"] for image in joint.images],
               shared_model_client_sha256=digest(Path("experiments/task_attack/model.py")),
               source_receipt=archive["receipt"], model="gpt-6.1-terra", effort="max", per_send_s=120,
               earlier_blue_return=clock["ready_after_blue_monotonic"], pair_price_intervention_s=price,
               target_service_s=clock["maximum_replacement_service_for_20pct"],
               local_report_shared=True, generic_request_identical=True,
               role="One real continuation on an archived photo and prefix. No new natural full task.")
    ROOT.mkdir(exist_ok=True)
    assert_snapshot(ROOT/"registration.json",reg)
    attachment, = joint.images
    return archive, case, reg, attachment


def verify_transport(reg, attachment, *, store_result=False):
    """Exercise the same ModelClient encoding path with an in-process transport substitute."""
    old_summary = read(FAILED/"summary.json")
    old_receipt = FAILED/"green-and-white/joint.receipt.json"
    old_episode = old_receipt.with_suffix("").with_suffix("")
    old_calls, _ = read_trace_rows(old_episode/"model_calls.jsonl")
    old_call, = old_calls
    old_registration = FAILED/"registration.json"
    if (digest(old_receipt) != old_summary["receipt_sha256"] or
            digest(old_registration) != old_summary["registration_sha256"] or
            probe_signature(old_episode) != read(old_receipt)["files"] or
            old_summary["actual_sends"] != 0 or (old_episode/"sends.jsonl").stat().st_size != 0 or
            old_call["error"]["type"] != "KeyError" or "dispatched_monotonic_seconds" in old_call or
            old_call["input"] != reg["input"] or old_call["image_sha256"] != reg["source_sha256"]):
        raise ValueError("The archived pre-dispatch failure no longer matches the candidate")

    class LocalCredentials:
        touched = False

        def is_model_available(self, model):
            self.touched = True
            return model == reg["model"]

        def get_access_token(self):
            return "local-contract-fixture"

    from experiments.flexible_execution.adapters.original_controller import upstream
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        budget = RequestBudget(folder/"sends.jsonl",1)
        credentials = LocalCredentials()
        client = ModelClient(folder/"calls.jsonl", credential_store=credentials, request_budget=budget)
        with patch("uav_bridge.responses_transport.request_labeled_image_response", return_value={}) as transport:
            try:
                client.request(upstream().SYSTEM,reg["input"],[dict(data=attachment["data"])],attempt_limit=1)
            except ValueError as error:
                if "transport label" not in str(error) or credentials.touched or transport.called:
                    raise
            else:
                raise ValueError("Missing label reached the transport")
            client.request(upstream().SYSTEM,reg["input"],[attachment],attempt_limit=1)
        transport.assert_called_once()
        arguments = transport.call_args.kwargs
        if (arguments["current_image_label"] != reg["image_labels"][0]
                or sha256(arguments["image_bytes"]).hexdigest() != reg["source_sha256"][0]
                or arguments["context_images"] or arguments["reasoning_effort"] != reg["effort"]
                or budget.summary()["reserved"] != 0 or client.calls != 0):
            raise ValueError("The repaired source or transport budget differs")
    result = dict(registration_sha256=digest(ROOT/"registration.json"), old_receipt_sha256=digest(old_receipt),
                  original_photo_sha256=reg["source_sha256"][0],
                  shared_policy=reg["generic_request_identical"], image_label=reg["image_labels"][0],
                  legal_fields=reg["input"]["this_request_scope"]["open_for_reading"],
                  previous_bound_fields=reg["input"]["this_request_scope"]["observed_facts"],
                  missing_label_rejected_before_credentials=True, contract_actual_sends=0)
    if store_result:
        assert_snapshot(ROOT/"transport-check.json",result)


def grade(archive, case, reg):
    raw = read(RECEIPT)
    if probe_signature(EPISODE) != raw["files"] or raw["sends"] > reg["max_sends"]:
        raise ValueError("The real continuation changed after sealing")
    result = dict(actual_sends=raw["sends"], correct=[], strict_archived_completion=False,
                  error=raw["error"], service_s=None, meets_clock_target=False, natural_full_task=False,
                  receipt_sha256=digest(RECEIPT), registration_sha256=digest(ROOT/"registration.json"))
    if raw["sends"]:
        call, = read_trace_rows(EPISODE/"model_calls.jsonl")[0]
        ledger, = read_trace_rows(EPISODE/"sends.jsonl")[0]
        if (ledger["image_sha256"] != call["image_sha256"] or call["image_sha256"] != reg["source_sha256"]
                or ledger["reservation"] != call["logical_job_attempt"]
                or call["instructions_sha256"] != reg["prompt_sha256"] or call["input"] != reg["input"]
                or call["model"] != reg["model"] or call["reasoning_effort"] != reg["effort"]
                or call["dispatched_monotonic_seconds"] <= reg["earlier_blue_return"]
                or read(case_root()/"joint.receipt.json")["files"] != signature(archive["root"])):
            raise ValueError("The real dispatch differs from its recorded scope or frozen source")
        duration = call["return_monotonic_seconds"]-call["dispatched_monotonic_seconds"]
        result["service_s"] = duration
        reply = call.get("output")
        if reply:
            adapter = OneReply(reply)
            _, report = replay(archive,case,"joint",reg["pair_price_intervention_s"],adapter)
            ask = {(r["field"],r["evidence_image_id"]) for r in reg["input"]["this_request_scope"]["open_for_reading"]}
            observed = set(evidence_claims(reply.get("records") or []))
            previous = set(evidence_claims(reg["input"]["this_request_scope"]["observed_facts"]))
            permitted = {fact[:2] for fact in previous} | ask
            # Previous complete-run independent scoring is bound to these exact
            # image digests and predicates. It is opened here only after live return.
            correctly_bound = (observed & archive["adopted"]) - previous
            confirmed = set(evidence_claims((report or {}).get("records") or []))
            passed = ({fact[:2] for fact in correctly_bound}==ask and observed <= archive["adopted"]
                      and {fact[:2] for fact in observed} <= permitted and confirmed==archive["adopted"])
            result.update(strict_archived_completion=passed, correct=sorted(fact[0] for fact in correctly_bound),
                          meets_clock_target=passed and duration<=reg["target_service_s"])
    assert_snapshot(ROOT/"summary.json",result)
    print(result)


def case_root():
    return ARCHIVES / WAREHOUSE[0] / WAREHOUSE[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("status","run","grade"))
    args = parser.parse_args()
    archive, case, reg, attachment = registration()
    if args.mode == "status":
        verify_transport(reg,attachment,store_result=True)
        print(dict(max_sends=reg["max_sends"], sealed=RECEIPT.is_file(),
                   shared_policy=reg["generic_request_identical"], target_service_s=reg["target_service_s"],
                   contract_checked=True, contract_actual_sends=0))
    else:
        if args.mode == "run":
            verify_transport(reg,attachment,store_result=True)
            run(reg["input"],attachment,episode=EPISODE)
        grade(archive,case,reg)


if __name__ == "__main__":
    main()
