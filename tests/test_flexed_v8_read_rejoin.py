"""Fast off-line boundaries and interventions, using synthetic observations."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8.inbound import capacity
from research.flexed_v8.mobile import State
from research.flexed_v8.read_rejoin import ReturnWindow, reserve, costs
from research.flexed_v8.referee import read
from scripts.flexed_v8_prefix_choices import checked_grants
from scripts.flexed_v8_retry_window import CONFIG,enumerate_costs,pressure,front_loss,rapid,redirect

OPT=dict(read(CONFIG)["policy"],recover_while_reading=True)
ORDER=tuple("S%d"%i for i in range(1,6))
START=State(ORDER,{},"S1",0.,709.51,12,2,235.,retry_window=True)


class Payment(TestCase):
    def test_full_single_miss_tour_and_calendar(self):
        old=capacity(replace(START,retry_window=False),"S2",OPT)
        new=capacity(START,"S2",OPT)
        self.assertFalse(old["ok"])
        self.assertTrue(new["ok"])
        self.assertEqual((old["seconds"],new["seconds"]),(726.25,707.75))
        for k in ("motion","sends","branches","extra_confirmation","retry_legs"):
            self.assertEqual(old[k],new[k])
        self.assertEqual(costs(OPT),(79.,73.,36))
        r=enumerate_costs(OPT)
        self.assertTrue(r["covered"])
        self.assertEqual(r["count"],272)
        self.assertEqual(r["maxima"],dict(seconds=707.75,sends=12,motion=175.))
        for field,v in (("motion_left",175),("sends",11),("remaining",707.75)):
            self.assertFalse(capacity(replace(START,**{field:v}),"S2",OPT)["ok"])

    def test_no_credit_for_other_programs(self):
        self.assertFalse(capacity(START,"S2",dict(OPT,recover_while_reading=False))["ok"])
        self.assertFalse(capacity(START,"S2",dict(OPT,strict_sweep_receipt=False))["ok"])
        self.assertIsNone(reserve(START,ORDER[::-1],OPT))
        for changed in (dict(retry_window=False),dict(order=ORDER[::-1]),dict(facts={"D2":"x"}),
                        dict(shutter=False),dict(age=49.),dict(retry_spent="yes")):
            self.assertIsNone(reserve(replace(START,**changed),ORDER,OPT))
        self.assertIsNone(reserve(START,("S1","D2"),OPT))
        s=replace(START,remaining=727.)
        self.assertTrue(capacity(s,"S2",OPT)["ok"])
        self.assertNotIn("retry_during_read",capacity(s,"S2",OPT))
        self.assertNotIn("retry_during_read",capacity(replace(START,local_detail=True),"S2",OPT))

    def test_retry_concurrency_never_free(self):
        self.assertEqual(costs(dict(OPT,service_bound=10.)),(41.,49.5,36))
        with self.assertRaises(ValueError):
            costs(dict(OPT,service_bound=-2.))
        self.assertEqual(reserve(replace(START,retry_spent=True),ORDER,OPT).sends,0)

    def test_authority_is_from_first_actual_reply(self):
        reply=dict(work=dict(sweep=list(ORDER),finish="H",detail_if="cracked",on_owed="on_return"))
        grant=dict(local=False,on_owed=True)
        self.assertFalse(checked_grants(reply,grant,ORDER).on_record)
        self.assertRaises(ValueError,checked_grants,reply,dict(grant,local=True),ORDER)
        self.assertRaises(ValueError,checked_grants,reply,dict(grant,on_order=True),ORDER)


class RepeatInLoop(TestCase):
    def test_four_directional_legs_and_fresh_retry(self):
        r=pressure(OPT)
        self.assertTrue(r["complete"])
        self.assertEqual(r["dispatches"],14)
        self.assertEqual(r["order"][5:12],["D5","via-S4","D4","via-S5","D5","via-S4","D4"])
        self.assertEqual(r["questions"][6:9],[["D5"],["D5"],["D4"]])
        self.assertIn((2,"S2"),r["advances"])
        self.assertIn((9,"D4"),r["advances"])
        self.assertEqual([k[2] for k in r["later"][:2]],["paid-return-overlap","rejoin-on-read"])
        off=pressure(OPT,enabled=False)
        self.assertTrue(off["complete"])
        self.assertNotIn((2,"S2"),off["advances"])
        self.assertNotIn((9,"D4"),off["advances"])

    def test_partial_case_revocation_and_fresh_front(self):
        half=pressure(OPT,"partial")
        self.assertTrue(half["complete"])
        self.assertNotIn((8,"D4"),half["advances"])
        self.assertIn((9,"D4"),half["advances"])
        cancelled=pressure(OPT,"cancel")
        self.assertTrue(cancelled["complete"])
        self.assertNotIn((9,"D4"),cancelled["advances"])
        front=front_loss(OPT,"S1","follow")
        self.assertTrue(front["complete"])
        self.assertEqual(front["order"][:4],["S1","S2","S1","S2"])

    def test_directed_change_and_early_reply(self):
        for partial in (False,True):
            case=redirect(OPT,partial,not partial)
            self.assertTrue(case["complete"] and case["obeyed"])
        self.assertTrue(rapid(OPT)["at_origin"])

    def test_changed_camera_record_does_not_enable_a_second_flight(self):
        original=ReturnWindow.fresh_retry
        inspected=[]
        def check(window,loop,prior,data,images):
            if not window.retry:
                return False
            self.assertTrue(original(window,loop,prior,data,images))
            for img in (window.retry[2],data["current_image_id"]):
                frame=read(loop.root/(img+".json"))
                active=loop.robot.flight.frames[frame["exposure"]]
                for k,bad in (("position",dict(x=20,y=4,z=1)),("epoch","wrong"),
                              ("yaw",1.15),("after",1.e8),("ros_stamp",0.)):
                    with patch.dict(active,{k:bad}):
                        self.assertFalse(original(window,loop,prior,data,images))
                        inspected.append(k)
            return False
        with patch.object(ReturnWindow,"fresh_retry",check):
            case=pressure(OPT)
        self.assertEqual(len(inspected),10)
        self.assertNotIn((9,"D4"),case["advances"])
        self.assertTrue(case["complete"])
