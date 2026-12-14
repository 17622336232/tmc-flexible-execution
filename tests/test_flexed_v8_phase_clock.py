"""No network. Local fixture reaches distinct stages without logging headers."""
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch


class PhaseClock(TestCase):
    def run_local(self,mode):
        from scripts.flexed_v8_online import RobotModel
        from experiments.flexible_execution.request_budget import RequestBudget
        with TemporaryDirectory() as room,patch.object(sys,"path",[str(Path("bridge").resolve()),*sys.path]):
            from uav_bridge import responses_transport as link
            root=Path(room)
            token="dummy-private-value"
            store=SimpleNamespace(is_model_available=lambda _:True,get_access_token=lambda:token)
            client=RobotModel(root/"calls.jsonl",timeout=1.,effort="medium",credential_store=store,
                               request_budget=RequestBudget(root/"sends.jsonl",1),experiment="flexed-v8-simulation")
            text=json.dumps(dict(ok=True))
            valid=dict(type="response.completed",response=dict(status="completed",
                output=[dict(type="message",role="assistant",content=[dict(type="output_text",text=text)])]))
            class Stream(BytesIO):
                status=200
                headers={"Content-Type":"text/event-stream","x-request-id":"private-header"}
                def readline(self,*args):
                    if mode=="header-only" or mode=="interrupted" and self.tell()==len(self.getvalue()):
                        raise TimeoutError()
                    return super().readline(*args)
            def local(request,timeout):
                if mode=="before-headers":
                    raise TimeoutError()
                delta=dict(type="response.output_text.delta",output_index=0,content_index=0,delta=text)
                frames=[delta] if mode=="interrupted" else [valid]
                return Stream("".join("data: "+json.dumps(event)+"\n\n" for event in frames).encode())
            with patch.object(link.urllib.request,"build_opener",return_value=SimpleNamespace(open=local)):
                if mode=="success":
                    self.assertEqual(client.request("local",{},[dict(label="test",data=b"\xff\xd8\xff\xd9")]),dict(ok=True))
                else:
                    with self.assertRaises(link.TransportError) as caught:
                        client.request("local",{},[dict(label="test",data=b"\xff\xd8\xff\xd9")])
                    self.assertEqual(caught.exception.code,"timeout")
            raw=(root/"calls.jsonl").read_text()
            self.assertEqual(client.calls,1)
            self.assertNotIn("private-header",raw)
            self.assertNotIn(token,raw)
            data=json.loads(raw)
            phases=data["service_phase_seconds"]
            self.assertEqual(list(phases.values()),sorted(phases.values()))
            self.assertTrue(all(0<=x<=data["wall_seconds"] for x in phases.values()))
            return set(phases)

    def test_distinguish_no_headers_from_no_stream(self):
        self.assertEqual(self.run_local("before-headers"),{"open"})
        self.assertEqual(self.run_local("header-only"),{"open","headers"})
        self.assertEqual(self.run_local("interrupted"),{"open","headers","event","first_text"})
        self.assertEqual(self.run_local("success"),{"open","headers","event","accepted"})

    def test_real_overlap_cut_at_delta_does_not_double_count_motion(self):
        from scripts.flexed_v8_service_phases import split
        row=dict(logical_job_attempt=1,dispatched_monotonic_seconds=40.,return_monotonic_seconds=50.,
            image_sha256=["local"],output={},service_phase_seconds=dict(
                open=.2,headers=2.,event=3.,first_text=6.,accepted=9.8))
        v=split(row,[(39.,41.),(45.,47.),(49.,52.)])
        self.assertEqual((v["early_body_s"],v["late_body_s"],v["blocked_pre_s"],v["blocked_post_s"]),
                         (2.,2.,4.,2.))
        for key,value in (("event",9.),("open",float("nan")),("accepted",10.5)):
            with self.assertRaises(ValueError):
                split(dict(row,service_phase_seconds={**row["service_phase_seconds"],key:value}),[])
        with self.assertRaises(ValueError):
            split(dict(row,service_phase_seconds={"open":.1,"accepted":1.}),[])
        row["service_phase_seconds"].pop("first_text")
        self.assertEqual(split(row,[])["post_s"],0.)
