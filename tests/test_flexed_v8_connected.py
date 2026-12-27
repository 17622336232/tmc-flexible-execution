import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from research.flexed_v8.connection import (SimulatedOpening,completed,remember,tag,History,
                                           adapted,condition)


def fixture():
    series=[]
    stamps={}
    for j in range(4):
        b=str(j)
        d=dict(block=b,field="count",each=[],together=[])
        for kind,size in (("each",4),("together",1)):
            cell=dict(scope="instrument",status="complete",observations=[dict(scope="instrument")]*size,
                      duration=[5.]*size,write_s=[1.]*size,values=[1,0,1,1])
            stamps[tag(b,kind,cell)]=1.1
            d[kind].append(cell)
        series.append(d)
    return series,History({"count":(.6,2.0,4)},stamps)


def initial():
    return dict(experiment="flexed-v8-simulation",model="gpt-6.1-terra",reasoning_effort="medium",
        role="robot",logical_job_attempt=1,output={"work":[]},dispatched_monotonic_seconds=2.,
        return_monotonic_seconds=8.,connection_phase_seconds=dict(tls=1.,submitted=1.1),
        input={"geometry":{"station":"H"}})


class KnownTime(unittest.TestCase):
    def test_complete_first_only(self):
        with TemporaryDirectory() as p:
            v=initial()
            file=Path(p)/"model_calls.jsonl"
            m=SimpleNamespace(experiment=v["experiment"],calls=1,role="robot",effort="medium",
              last_experiment_clock=(1,2.,8.),log=file,simulated_opening=SimulatedOpening(2.))
            self.assertIsNone(completed(m))
            for bad in ({"error":"timeout"},{"role":"observer"},{"return_monotonic_seconds":9.},
                        {"logical_job_attempt":2},{"output":None},{"input":{"question_photos":[1]}},
                        {"connection_phase_seconds":{"tls":3,"submitted":2}},
                        {"connection_phase_seconds":{"tls":True,"submitted":2}},
                        {"connection_phase_seconds":{"tls":2,"submitted":7}}):
                file.write_text(json.dumps(dict(v,**bad))+"\n")
                self.assertIsNone(completed(m))
            file.write_text(json.dumps(v))
            self.assertIsNone(completed(m))
            file.write_text((json.dumps(v)+"\n")*2)
            self.assertIsNone(completed(m))
            file.write_text(json.dumps(v)+"\n")
            self.assertEqual(completed(m),1.)
            m.calls=2
            self.assertIsNone(completed(m))

    def test_simulated_clock_cannot_override_transport(self):
        m=SimpleNamespace(calls=0,simulated_opening=SimulatedOpening(2.))
        self.assertIsNone(completed(m))
        m.calls=1
        self.assertEqual(completed(m),2.)
        m.experiment="different"
        self.assertIsNone(completed(m))

    def test_new_tick_does_not_leak(self):
        m=SimpleNamespace(calls=1,simulated_opening=SimulatedOpening(2.))
        r=SimpleNamespace(costs=SimpleNamespace(prior={}),log=lambda *a,**k:None)
        w=SimpleNamespace(robot=r,loop=SimpleNamespace(method="flexed",step=1,options={"compute_ms":40}),
                          plan=True,book=SimpleNamespace(facts={}))
        remember(w,m,initial()["input"])
        self.assertEqual(r.costs.opening_tls,2.)
        self.assertFalse(r.costs.prior)
        w.loop.step=2
        remember(w,m,initial()["input"])
        self.assertIsNone(r.costs.opening_tls)

    def test_residual_and_scope(self):
        rows,network=fixture()
        sample=rows[0]["each"][0]
        for extra in (dict(status="timeout"),dict(scope="controller"),dict(recovered_s=1.)):
            rows[0]["each"].append(dict(sample,**extra))
        snapshot=deepcopy(rows)
        result,log=adapted(rows,"count",network,1.6,45.,4)
        self.assertEqual(rows,snapshot)
        self.assertEqual(log["retained"],3)
        self.assertEqual(result[0]["each"][1:],rows[0]["each"][1:])
        for slot in ("each","together"):
            c=result[0][slot][0]
            self.assertEqual(c["values"],sample["values"])
            self.assertEqual(c["duration"][0],5.5)
            self.assertEqual(c["write_s"][0],1.5)
            self.assertEqual(c["duration"][0]-c["write_s"][0],4.)

    def test_fail_closed(self):
        rows,network=fixture()
        for x in (0.,.1,float("nan"),float("inf"),None,True,2.2):
            self.assertIs(adapted(rows,"count",network,x,45.,4)[0],rows)
        self.assertIs(adapted(rows,"count",network,2.,5.,4)[0],rows)
        self.assertIs(adapted(rows,"different",network,2.,45.,4)[0],rows)
        rows[0]["each"][0]["write_s"][0]=1.3
        self.assertIs(adapted(rows,"count",network,2.,45.,4)[0],rows)
        self.assertIs(condition(rows,"count",None,{})[0],rows)


class ActuatorTest(unittest.TestCase):
    def test_reading_without_early_claims(self):
        from scripts.flexed_v8_connected_flights import admitted,controls,study
        for n,bits in ((81,"0110"),(83,"1001"),(87,"1000")):
            role=controls(study(n))["inspection"]
            self.assertEqual(admitted(role,[1,4,4,2]),bits)
            with self.assertRaises(ValueError):
                admitted(role,[1,4,2])
            with self.assertRaises(ValueError):
                admitted(role,[1,4,None,2])

    def test_clock_stops_at_first_different_question(self):
        from scripts.flexed_v8_connected_flights import device
        class Reader:
            calls=2
            periods=(4.,1.,6.,2.)
            starts={}
            submissions={}
            def slot(self):
                self.starts[self.calls]=0.
                self.submissions[self.calls]=self.periods[1]
                return self.periods[0]
        record=[]
        r=device(Reader,([1,2,3,4],{("S1",):(7.,2.),("S2",):(18.,6.)}),1.,record)()
        r.dispatch_signal=SimpleNamespace(sites=("S1",))
        self.assertEqual(r.slot(),7.)
        r.dispatch_signal.sites=("D1",)
        self.assertEqual(r.slot(),4.)
        r.dispatch_signal.sites=("S2",)
        self.assertEqual(r.slot(),4.)
        self.assertEqual([x["reused"] for x in record],[True,False,False])
