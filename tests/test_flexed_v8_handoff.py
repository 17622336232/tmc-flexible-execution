"""No network. Stress the strict prefix recovery and temporal bookkeeping."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.flexed_v8_handoff import inspect
from scripts.flexed_v8_diagnostics import write
from research.flexed_v8.history import digest
from scripts.flexed_v8_evaluation import multi_source_count,decompose

class PrefixRecovery(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.reg=dict(arm_order=[["a",m] for m in ("flexed","original","typefly")],
                      config=dict(model="gpt-6.1-terra",effort="medium",per_arm=6,max_sends=18,deadline=300))
        write(self.root/"registration.json",self.reg)

    def arm(self,method,error=None,status=None,account=False):
        folder=self.root/"a"/method
        p=folder/"private/robot"
        p.mkdir(parents=True)
        write(folder/"start.json",dict(lock=digest(self.root/"registration.json")))
        failure=dict(type="TransportError",code=error,status=status)
        run=dict(live=True,started=10)
        if error:
            run["error"]=failure
        if account:
            run["external"]="subscription_sharing_usage_limit_exceeded"
        write(folder/"result.json",run)
        write(folder/"grade.json",dict(strict=not error,capped_s=300 if error else 10,sends=1,
                                       failures=[error] if error else []))
        (p/"model_calls.jsonl").write_text(json.dumps({"error":failure} if error else {"output":{}}))
        (p/"sends.jsonl").write_text(json.dumps(dict(reservation=1,model="gpt-6.1-terra",reasoning_effort="medium")))

    def test_only_existing_prefix(self):
        self.arm("flexed","timeout")
        i,n,ev=inspect(self.root,self.reg,0)
        self.assertEqual((i,n),(1,1))
        self.arm("original")
        j,m,e2=inspect(self.root,self.reg,0)
        self.assertEqual((j,m),(2,2))
        self.assertEqual(ev,e2)

    def test_refuse_repeat(self):
        self.arm("flexed","timeout")
        self.arm("original","timeout")
        with self.assertRaises(ValueError):
            inspect(self.root,self.reg,0)

    def test_never_after_quota(self):
        self.arm("flexed","timeout",account=True)
        with self.assertRaises(ValueError):
            inspect(self.root,self.reg,0)

    def test_preserve_gap(self):
        self.arm("flexed","timeout")
        self.arm("typefly")
        with self.assertRaises(ValueError):
            inspect(self.root,self.reg,0)

    def test_not_a_timeout(self):
        self.arm("flexed","timeout",429)
        with self.assertRaises(ValueError):
            inspect(self.root,self.reg,0)

class AuditSignals(unittest.TestCase):
    def test_repeated_records_do_not_count(self):
        def answer(*items):
            return dict(input=dict(recent_images=[dict(image_id="old")],current_image_id="new"),
                       output=dict(records=[dict(object_id=k,evidence_image_id=s,facts=dict(visible=True))
                                            for k,s in items]))
        a=("A","old")
        b=("B","new")
        self.assertEqual(multi_source_count([answer(a),answer(a,b)]),0)
        self.assertEqual(multi_source_count([answer(a,b),answer(a,b)]),1)
        self.assertEqual(multi_source_count([answer(a,("B","unavailable"))]),0)

    def test_no_repricing_failures(self):
        x=dict(block="b",case="c",calls=3,wait_s=7.,capped_s=15.,method="original",strict=True,status="sealed")
        z=decompose([x,dict(x,method="flexed",strict=False,capped_s=300.)])[0]
        self.assertFalse(z["strict_pair"])
        self.assertEqual(z["capped_delta"],-285.)
        self.assertNotIn("elapsed_delta",z)
class MetadataFailure(unittest.TestCase):
    def test_public_classification_remains_fail_closed(self):
        from bridge.uav_bridge.responses_transport import TransportError,_metadata_event
        def check(payload):
            return {"type":"response.metadata",
                    "metadata":{"openai_chatgpt_moderation_metadata":payload}}
        def moderation(block,refusal):
            output=dict(results=[dict(category_flags=dict(REFUSED=refusal))],is_blocked=block)
            return dict(generation=dict(omnimod=dict(protection_type="fixture",outputs=[output])))
        for sample,kind in [
                (None,"metadata_stage_type"),
                ({"untrusted-field":{}},"metadata_stage_unknown"),
                ({"prompt":False},"metadata_invalid"),
                (moderation(True,False),"metadata_blocked"),
                (moderation(False,True),"metadata_refused")]:
            with self.subTest(kind=kind),self.assertRaises(TransportError) as e:
                _metadata_event(check(sample),200,None)
            self.assertEqual(e.exception.code,"unsupported_output")
            self.assertEqual(e.exception.body_shape,kind)
            self.assertNotIn("untrusted-field",str(vars(e.exception)))
        _metadata_event(check(moderation(False,False)),200,None)

    def test_no_retry_or_free_form_transport_detail_in_logs(self):
        from experiments.task_attack.model import ModelClient
        from experiments.flexible_execution.request_budget import RequestBudget
        from unittest.mock import patch
        from types import SimpleNamespace
        import sys
        with patch.object(sys,"path",[str(Path("bridge").resolve()),*sys.path]):
            from uav_bridge.responses_transport import TransportError
            store=SimpleNamespace(is_model_available=lambda _:True,get_access_token=lambda:"not-a-credential")
            for kind in ("metadata_stage_type","metadata_stage_unknown","metadata_refused",
                         "metadata_invalid","metadata_blocked","untrusted-field"):
                with self.subTest(kind=kind),TemporaryDirectory() as d:
                    root=Path(d)
                    log=root/"calls.jsonl"
                    mock_budget=RequestBudget(root/"sends.jsonl",3)
                    model=ModelClient(log,effort="medium",credential_store=store,
                                      request_budget=mock_budget,experiment="flexed-v8-simulation")
                    def fixture(**kw):
                        kw["before_dispatch"]()
                        raise TransportError("unsupported_output","untrusted-field",200,body_shape=kind)
                    with patch("uav_bridge.responses_transport.request_text_response",side_effect=fixture) as fn:
                        with self.assertRaises(TransportError):
                            model.request("inspect",{})
                        self.assertEqual(fn.call_count,1)
                    raw=log.read_text()
                    self.assertNotIn("untrusted-field",raw)
                    self.assertNotIn("not-a-credential",raw)
                    line=json.loads(raw)
                    self.assertEqual(line["error"].get("diagnostic"),None if kind=="untrusted-field" else kind)
                    self.assertNotIn("output",line)
                    self.assertEqual(model.calls,1)
