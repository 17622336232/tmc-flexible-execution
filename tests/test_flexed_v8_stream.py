"""Chronology and missing-history stress. No model or external files required."""
from csv import DictReader
from copy import deepcopy
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase

from research.flexed_v8.stream_evidence import Context,trace,mark,lower_span
from research.flexed_v8.panel_timing import comparison_series,service_span
from research.flexed_v8.phase_history import calibrated
from scripts.flexed_v8_stream_sources import ORDER


def jobs():
    inputs=[{}]
    receipts={}
    state=[]
    for i,name in enumerate(ORDER,2):
        ident="img"+name
        record=dict(object_id=name,evidence_image_id=ident,facts=dict(blocked=True))
        inputs.append(dict(input=dict(question_photos=[dict(view=name,image_id=ident)],
            records=deepcopy(state),current_image_id=ident),output=dict(records=[record]),
            image_sha256=[name],instructions_sha256="f",dispatched_monotonic_seconds=10*i,
            return_monotonic_seconds=10*i+3))
        state.append(record)
        receipts[i]=dict(source_ids=[ident],accepted=[name],t=10*i+4)
    return inputs,receipts


def compare(a,r):
    return trace(a,r,[2,3,4,5],ORDER,width=1,signature="f")


class TestStream(TestCase):
    def test_detect_raw_history_mismatch(self):
        a,r=jobs()
        self.assertTrue(compare(a,r).exact)
        a[-1]["input"]["records"].append(dict(object_id="D3"))
        q=compare(a,r)
        self.assertEqual((q.valid,q.reason),(3,"detail-in-records"))
        a[-1]["input"]["records"].pop()
        a[-1]["input"]["records"][0]["facts"]["blocked"]=False
        self.assertEqual(compare(a,r).reason,"different-records")
        a,r=jobs()
        r[3]["t"]=70
        self.assertEqual(compare(a,r).valid,2)
        r[3]["accepted"]=[]
        self.assertEqual(compare(a,r).reason,"prior-not-accepted")

    def test_no_admission_by_future_answer(self):
        a,r=jobs()
        a[-1].pop("output")
        del r[5]
        self.assertTrue(compare(a,r).exact)
        a[2]["input"].pop("current_image_id")
        self.assertEqual(compare(a,r).valid,1)
        a,r=jobs()
        a.insert(4,{})
        self.assertEqual(trace(a,r,(2,3,4,6),ORDER,width=1,signature="f").reason,
                         "intervening-service")
        self.assertRaises(ValueError,trace,a,r,(2,2),ORDER,width=1,signature="f")

    def test_failure_retained_in_each_position(self):
        x=dict(scope="instrument",duration=[1,1,1,1],status="complete")
        raw=[dict(block="b",each=[dict(x,status="timeout"),x],together=[],disagreement=True)]
        original=deepcopy(raw)
        flags={("b","each",i):Context(1,4,"detail-in-records",(2,4,5,6),3,0) for i in range(2)}
        changed=mark(raw,flags)
        self.assertEqual(raw,original)
        self.assertEqual(changed[0]["each"][0],raw[0]["each"][0])
        self.assertEqual(changed[0]["each"][1]["scope"],"different-prefix")
        self.assertTrue(changed[0]["disagreement"])

    def test_bounds_include_overlap_with_the_next_leg(self):
        x=dict(duration=[4.,6.,8.,10.],write_s=[1.,2.,3.,1.])
        for legs in product((0.,3.,10.),repeat=3):
            payments=[lower_span(x,legs,k) for k in range(5)]
            self.assertEqual(sorted(payments),payments)
            self.assertAlmostEqual(payments[-1],service_span(x,legs))
            self.assertAlmostEqual(payments[-1]-payments[-2],10.)
            self.assertAlmostEqual(payments[3]-payments[2],8.-min(5.,legs[-1]))
        self.assertRaises(ValueError,lower_span,x,(-1.,2.,3.),4)
        self.assertRaises(ValueError,lower_span,x,(1.,2.,3.),5)

    def test_only_initial_panel_changes_and_only_for_declared_order(self):
        planned=NS(order=ORDER)
        context=dict(order=ORDER,series=["limited"])
        bank=dict(series=[],first_streams=context)
        prior=dict(two_views=[],stage_series=[],first_streams="stale")
        schema=NS(single_target=True,name=lambda k:"blocked")
        data=calibrated(prior,bank,schema,4,panel_only=True)
        self.assertEqual(comparison_series(planned,data),["limited"])
        self.assertEqual(comparison_series(NS(order=ORDER[::-1]),data),())
        self.assertEqual(data["stage_series"],[])
        fresh=calibrated(data,dict(series=[]),schema,4,panel_only=True)
        self.assertNotIn("first_streams",fresh)
        self.assertEqual(comparison_series(planned,fresh),[])

    def test_published_denominators(self):
        def table(k):
            with Path("docs/FLEXED_V8_STREAM_"+k+".csv").open() as f:
                return list(DictReader(f))
        self.assertEqual(len(table("RECORDS")),122)
        self.assertEqual({v["role"]:int(v["blocks"]) for v in table("COUNTS")
                    if v["scenario"]=="strict"},dict(blocked=3,reading=5,cracked=1,box_count=3))
        for row in table("PAIRS"):
            self.assertLessEqual(float(row["bound_s"]),float(row["gain_s"]))
        for label in ("old","new","strict"):
            self.assertEqual(sum(int(r["distinct"]) for r in table("TASKS")
                          if r["scenario"]==label and r["phase"]=="all"),490)
