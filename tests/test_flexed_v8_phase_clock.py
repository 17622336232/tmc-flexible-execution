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


class ConnectionClock(TestCase):
    """Run the real stdlib request path on a fake socket, never the network."""
    def local(self,stall=None):
        from time import monotonic
        from threading import Event
        from socket import timeout
        import ssl
        with patch.object(sys,"path",[str(Path("bridge").resolve()),*sys.path]):
            from uav_bridge import responses_transport as link
        control=dict(cancelled=Event(),simulation_clock={})
        written=[]
        handshake=[]
        class Socket:
            closed=False
            def setsockopt(self,*args):
                pass
            def settimeout(self,*args):
                pass
            def close(self):
                self.closed=True
            def sendall(self,data):
                if stall=="upload":
                    raise timeout()
                written.append(data)
            def makefile(self,*args,**kwargs):
                if stall=="response":
                    raise timeout()
                return BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
        connected=Socket()
        def dial(*args,**kw):
            if stall=="connect":
                raise timeout()
            if stall=="cancel-tcp":
                control["cancelled"].set()
            return connected
        def wrap(context,sock,**kw):
            if stall=="handshake":
                raise timeout()
            if stall=="cancel-tls":
                control["cancelled"].set()
            handshake.append((context.verify_mode,context.check_hostname,kw.get("server_hostname")))
            return sock
        handler=link._timed_https_handler(control,monotonic()+2.)
        opener=link.urllib.request.build_opener(link.urllib.request.ProxyHandler({}),handler,link._NoRedirect())
        req=link.urllib.request.Request(link._ENDPOINT,data=b"unit-example",method="POST")
        with patch.object(link.socket,"create_connection",dial),patch.object(ssl.SSLContext,"wrap_socket",wrap):
            if stall:
                with self.assertRaises((timeout,link.TransportError,link.urllib.error.URLError)):
                    opener.open(req,timeout=1)
            else:
                with opener.open(req,timeout=1) as response:
                    self.assertEqual(response.read(),b"{}")
                self.assertEqual(handshake,[(ssl.CERT_REQUIRED,True,"api.openai.com")])
                self.assertEqual(b"".join(written).count(b"unit-example"),1)
        if stall in ("cancel-tcp","cancel-tls"):
            self.assertTrue(connected.closed)
            self.assertFalse(written)
        marks=control["simulation_clock"]
        self.assertTrue(all(type(v) is float for v in marks.values()))
        self.assertEqual(list(marks.values()),sorted(marks.values()))
        return list(marks)

    def test_local_probes_never_change_security_or_retry(self):
        stages=["connecting","tcp","tls","submitted"]
        self.assertEqual(self.local(),stages)
        for i,k in enumerate(("connect","handshake","upload","response"),1):
            self.assertEqual(self.local(k),stages[:i])
        for name in ("cancel-tcp","cancel-tls"):
            self.local(name)

    def test_report_local_write_but_never_infer_old_connection_stages(self):
        from scripts.flexed_v8_service_phases import connection,split
        r=dict(logical_job_attempt=1,dispatched_monotonic_seconds=50.,return_monotonic_seconds=95.,
               image_sha256=[],error={"code":"timeout"},service_phase_seconds={"open":.05})
        self.assertIsNone(split(r,[])["connection"])
        mark=dict(connecting=.1,tcp=.3,tls=.6,submitted=1.2)
        rr=dict(r,connection_phase_seconds=mark)
        c=split(rr,[])["connection"]
        self.assertEqual(c["last"],"submitted")
        self.assertFalse(c["received_headers"])
        self.assertAlmostEqual(c["after_write_s"],43.8)
        for bad in (dict(tcp=.2),dict(mark,connecting=.02),dict(mark,submitted=46.),
                    dict(mark,tls=.2),dict(mark,tls=float("nan")),dict(mark,more=2.)):
            with self.assertRaises(ValueError):
                connection(dict(rr,connection_phase_seconds=bad),45.)
        for bad in ({},{"connecting":.1},dict(mark,submitted=1.6)):
            with self.assertRaises(ValueError):
                connection(dict(rr,connection_phase_seconds=bad,service_phase_seconds={"open":.05,"headers":1.5}),45.)
        c=connection(dict(rr,service_phase_seconds={"open":.05,"headers":1.5}),45.)
        self.assertTrue(c["received_headers"])
        self.assertAlmostEqual(c["after_write_s"],.3)


class HealthBoundary(TestCase):
    def test_check_only_if_the_last_position_ended_with_an_interruption(self):
        from scripts import flexed_v8_mobile_resume as resume
        with patch.object(resume,"verify_link",return_value={"anonymous_head":401}) as probe:
            for seq,n in (([],0),([3],7),([1,3],4)):
                self.assertIsNone(resume.check_before_start(seq,n))
            probe.assert_not_called()
            self.assertEqual(resume.check_before_start([1,3],3),{"anonymous_head":401})
            probe.assert_called_once_with()
        with patch.object(resume,"verify_link",side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                resume.check_before_start([1],1)

    def test_anonymous_link_requires_timing_and_exact_unauthorized_response(self):
        from urllib.error import HTTPError
        from time import monotonic
        from scripts import flexed_v8_mobile_resume as resume
        with patch.object(sys,"path",[str(Path("bridge").resolve()),*sys.path]):
            from uav_bridge import responses_transport as link
        for code in [401,403,429,503,None,"bad-clock"]:
            seen=[]
            def build(handler,clock):
                def issue(req,timeout):
                    seen.append((req.method,req.data,req.header_items(),timeout))
                    if code is None:
                        raise OSError("offline")
                    for name in ("connecting","tcp","tls","submitted"):
                        clock[name]=monotonic()
                    if code=="bad-clock":
                        clock.pop("tls")
                    raise HTTPError(link._ENDPOINT,401 if code=="bad-clock" else code,"denied",{},BytesIO())
                return SimpleNamespace(open=issue)
            with patch.object(link,"_timed_https_handler",side_effect=lambda c,d:c["simulation_clock"]),patch(
                    "urllib.request.build_opener",side_effect=build):
                if code==401:
                    self.assertEqual(resume.verify_link()["anonymous_head"],401)
                else:
                    with self.assertRaises(RuntimeError):
                        resume.verify_link()
            self.assertEqual(seen,[("HEAD",None,[],8)])
