"""Checks on the actual platform observation lookup. No model service."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

import test_flexed_v8_field_protocol as protocol
from research.flexed_v8.referee import lines
from research.flexed_v8.reuse import match
from scripts.flexed_v8_settled_service import protocol as admission


class Reuse(TestCase):
    def build(self,note=None):
        fixture=protocol.Corrections()
        self.addCleanup(fixture.doCleanups)
        robot,model,api,data=fixture.build(note=note or {})
        robot.single_measurement=True
        robot.timing_scope=replace(robot.timing_scope,reusable=True)
        robot.original_measurement_scope=robot.timing_scope
        return robot,model,api,data

    def test_authorized_lookup_preserves_first_real_receipt(self):
        r,m,api,_=self.build()
        self.assertTrue(api.probe("S1|S2"))
        payload=api.payload(["S1"])
        self.assertEqual(len(match(r,*payload,number=m.calls)),1)
        stamp=r.packet_ok
        self.assertTrue(api.probe("S1"))
        self.assertTrue(api.probe("S2|S1"))
        self.assertEqual(m.calls,1)
        self.assertEqual(r.packet_ok,stamp)
        self.assertTrue(api.probe("S2|S3"))
        self.assertEqual(m.calls,2)
        self.assertEqual(len(m.inputs[-1][0]["question_photos"]),2)
        calls=lines(r.root/"scheduler.jsonl")
        self.assertEqual(sum(v["event"]=="receipt" for v in calls),2)
        self.assertEqual([v["calls"] for v in calls if v["event"]=="reuse-accepted"],[[1],[1,1]])

    def test_uncertainty_is_never_credit(self):
        r,m,api,payload=self.build({"status":"未完成"})
        m.request("first",*payload)
        self.assertFalse(r.received_evidence)
        self.assertFalse(match(r,*payload,number=m.calls))

    def test_changed_confirmation_or_veto(self):
        r,m,api,_=self.build({"status":"未完成"})
        self.assertTrue(api.probe("S1"))
        self.assertEqual(m.calls,2)
        self.assertEqual(r.received_evidence["S1"].call,2)
        self.assertTrue(api.probe("S1"))
        self.assertEqual(m.calls,2)
        self.assertTrue(api.probe("S1",require_new=True))
        self.assertEqual(m.calls,3)
        d,images=api.payload(["S1"])
        self.assertFalse(match(r,d,images,number=1))
        for bad in ("task","field","value","image","flag"):
            q,images2=deepcopy((d,images))
            if bad=="task":
                q["authorized_task"]+=" changed"
            if bad=="field":
                q["question_photos"][0]["field"]="different"
            if bad=="value":
                q["records"][0]["facts"]={"box_count":True}
            if bad=="image":
                images2[0]["data"]+=b"."
            self.assertFalse(match(r,q,images2,number=m.calls,require_new=bad=="flag"))
        r.ledger.conflict.add("S3")
        self.assertFalse(match(r,d,images,number=m.calls))

    def test_new_capture_or_epoch_requires_original_sensor(self):
        r,m,api,_=self.build()
        self.assertTrue(api.probe("S4"))
        first=api.payload(["S4"])
        saved=r.received_evidence["S4"]
        r.received_evidence["S4"]=replace(saved,epoch=saved.epoch+"other")
        self.assertFalse(match(r,*first,number=m.calls))
        r.received_evidence["S4"]=saved
        api.capture()
        self.assertFalse(match(r,*first,number=m.calls))
        self.assertTrue(api.probe("S4"))
        self.assertEqual(m.calls,2)
        self.assertNotEqual(saved.image,r.received_evidence["S4"].image)
        self.assertFalse(match(r,*first,number=m.calls))

    def test_legacy_protocol_remains_unmodified(self):
        r,m,api,_=self.build()
        r.single_measurement=False
        api.probe("S1")
        api.probe("S1")
        self.assertEqual(m.calls,2)

    def test_fresh_operation_requires_an_actual_new_measurement(self):
        r,m,api,_=self.build()
        self.assertEqual(api.step("p",["S1"]),(True,False))
        self.assertEqual(api.step("p",["S1"]),(True,False))
        self.assertEqual(m.calls,1)
        self.assertEqual(api.step("p",["fresh:S1"]),(True,False))
        self.assertEqual(m.calls,2)
        self.assertEqual(m.inputs[-1][0]["records"],[])
        self.assertEqual(r.received_evidence["S1"].call,2)
        self.assertFalse(r.owed_rechecks)
        self.assertEqual(api.step("p",["S1"]),(True,False))
        self.assertEqual(m.calls,2)

    def test_unknown_recheck_is_not_a_released_fact(self):
        from unittest.mock import patch
        r,m,api,_=self.build()
        self.assertEqual(api.step("p",["S1"]),(True,False))
        def unknown(*a,**k):
            m.calls+=1
            return {"records":[]}
        with patch.object(m,"request",unknown):
            self.assertTrue(api.step("p",["fresh:S1"])[1])
        self.assertIn("S1",r.owed_rechecks)
        self.assertNotIn("S1",r.received_evidence)
        for op,args in (("p",["S1"]),("iv",["S1"]),("g",["D1"]),("s",[])):
            self.assertTrue(api.step(op,args)[1])
        self.assertFalse(api.submitted)
        self.assertEqual(api.step("p",["fresh:S1"]),(True,False))
        self.assertFalse(r.owed_rechecks)

    def test_no_authority_from_feature_flag_alone(self):
        r,m,api,_=self.build()
        r.timing_scope=replace(r.timing_scope,reusable=False)
        r.original_measurement_scope=r.timing_scope
        for _ in range(2):
            self.assertTrue(api.probe("S1"))
        self.assertEqual(m.calls,2)
        self.assertFalse(r.received_evidence)

    def test_distinct_source_for_each_experiment(self):
        self.assertEqual(admission(80).study(80)["id"],"row-cross80")
        self.assertEqual(admission(83).study(83)["id"],"row-cross83")
        from unittest.mock import patch
        with patch("scripts.flexed_v8_choice_protocol.authorized",return_value=False):
            with self.assertRaises(ValueError):
                admission(88)
        with patch("scripts.flexed_v8_choice_protocol.authorized",return_value=True):
            self.assertEqual(admission(88).study(88)["id"],"row-cross88")
        for n in (73,92,True,81.,None):
            with self.assertRaises(ValueError):
                admission(n)
