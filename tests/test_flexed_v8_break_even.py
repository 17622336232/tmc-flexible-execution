"""Changing the donor must not donate a missing observation or split a call."""
from unittest import TestCase

from scripts.flexed_v8_mobile_break_even import schedule,fields,joint_name


def trace(roles,setup=0.,extra=0.):
    idx={i:name for i,name in enumerate(roles,1)}
    return dict(roles=idx,durations=roles,action=[],gross=13.+setup+extra,setup=setup,
                name="flexed",limit=720.,
                services=[(100.*i,100.*i+roles[k],"model",i) for i,k in idx.items()])


class Costs(TestCase):
    def setUp(self):
        self.ordinary=trace(dict(entry=5.,S1=5.,S2=5.,D1=5.,S3=5.),setup=3.)
        self.merged=trace({"entry":3.,"S1+S2":6.,"D1+S3":7.},setup=1.,extra=4.)

    def test_no_free_credit_for_setup_or_incidental_read(self):
        r=schedule(self.merged,self.ordinary,self.ordinary["durations"],[5.,7.,10.],45.)
        self.assertEqual(r["setup_difference"],2.)
        self.assertAlmostEqual(r["pair_threshold_s"],9.)
        self.assertEqual(r["incidental_s"],{"D1+S3":7.})
        self.assertEqual(r["same_singles_observed_pair_delta_s"],3.)
        self.assertEqual(r["fixed_photo_deltas_s"],[4.,2.,-1.])
        self.assertEqual(r["break_even_extra_failure"][-1],0.)
        self.assertAlmostEqual(r["break_even_extra_failure"][0],4./(720.-38.+4.))

    def test_invalid_material_and_outside_support(self):
        self.assertFalse(joint_name(trace({"entry":3.,"D1+S2":2.})))
        self.assertFalse(joint_name(trace({"entry":3.,"S1+S3":2.})))
        with self.assertRaises(ValueError):
            fields(["entry","S1","S1+S2"])
        for donors in (self.merged["durations"],{},{"entry":10.},dict(self.ordinary["durations"],D1=0.)):
            with self.assertRaises(ValueError):
                schedule(self.merged,self.ordinary,donors,[6.],45.)
        for times in ([],[0.],[60.],[float("nan")]):
            with self.assertRaises(ValueError):
                schedule(self.merged,self.ordinary,self.ordinary["durations"],times,45.)

    def test_no_possible_savings(self):
        slow=dict(self.merged,gross=120.)
        v=schedule(slow,self.ordinary,self.ordinary["durations"],[5.],45.)
        self.assertEqual(v["pair_threshold_s"],0)
        self.assertLess(v["fixed_photo_deltas_s"][0],0)

    def test_one_service_lost_the_first_overlap(self):
        from scripts.flexed_v8_mobile_break_even import held_flight
        item=dict(roles={1:"entry",2:"S1",3:"S2"},name="without-merge",
                  services=[(0.,1.,"model",1),(2.,7.,"model",2),(8.,13.,"model",3)],
                  action=[(2.,6.,"move","S2"),(8.,12.,"move","S3")])
        result=held_flight(item,"S1","S2",6.5,{"S1":5.,"S2":5.},.04)
        self.assertAlmostEqual(result["saved_s"],-.54)
        self.assertEqual(result["two_blocks_s"],2.)
        self.assertEqual(result["one_block_s"],2.5)


class Positions(TestCase):
    def test_same_paired_service_may_cancel_exactly(self):
        from scripts.flexed_v8_mobile_break_even import placement
        def row(name,pair,prices):
            result=dict(available=True,pair=pair,raw_eligible=True,by_clock={
                donor:dict(earlier_pair_scenarios=[x-5,x-6,x-7],measured={"saved_s":x-6})
                for donor,x in zip(("typefly","common","without-merge"),prices)})
            return dict(reference="without-merge",pair_method=name,same_route=result)
        earlier=row("without-history","S2+S3",[0,1,2])
        chosen=row("flexed","S3+S4",[4,0,1])
        p=placement([earlier,chosen])
        self.assertEqual(p["all_donors"]["n"],3)
        self.assertTrue(all(t["cancels"] for t in p["clocks"]))
        self.assertEqual(p["all_donors"]["equal_s"]["signs"],[1,0,2])
        self.assertEqual(p["same_reader"]["n"],2)
        self.assertEqual(p["same_reader"]["equal_s"]["mean"],-1)
        chosen["same_route"]["by_clock"]["common"]["earlier_pair_scenarios"][1]+=2
        self.assertFalse(placement([earlier,chosen])["clocks"][1]["cancels"])


class ReferenceBinding(TestCase):
    def test_same_object_only_and_never_add_or_change_a_value(self):
        from scripts.flexed_v8_mobile_binding import Ledger,binding
        ledger=Ledger(("S1","S2"),"old")
        views={"p1":dict(key="S1",epoch="old"),"p2":dict(key="S1",epoch="old"),
               "p3":dict(key="S2",epoch="old"),"p4":dict(key="S1",epoch="other")}
        row=dict(object_id="S1",facts={"cracked":True},evidence_image_id="p1")
        ledger.rows["S1"]=row
        original=dict(outcome="accepted",records=[dict(row,evidence_image_id="p2")])
        fixed,edits=binding(original,ledger,views)
        self.assertEqual(len(edits),1)
        self.assertEqual(fixed["records"],[row])
        self.assertEqual(original["records"][0]["evidence_image_id"],"p2")
        for key in ("p3","p4","missing"):
            self.assertFalse(binding(dict(original,records=[dict(row,evidence_image_id=key)]),ledger,views)[1])
        for report in (dict(original,outcome="incomplete"),dict(original,records=[]),
                       dict(original,records=[dict(row,evidence_image_id="p2",facts={"cracked":False})])):
            self.assertEqual(binding(report,ledger,views),(report,[]))
        ledger.conflict.add("S1")
        self.assertFalse(binding(original,ledger,views)[1])
class Timelines(TestCase):
    def test_waiting_credit_requires_actual_prior_approval(self):
        from scripts.flexed_v8_mobile_factorial import execute
        body=dict(next=4.,third=4.,repeat=5.,detour=5.,fourth=4.,fifth=4.,near=4.,
                  inbound=9.,short=6.,long=13.)
        clocks={k:5. for k in ("S2","S3","S4","S5","S6","D5","D2")}
        vals=[execute(k,body,clocks,6.,6.,.04,0.) for k in ("single","pair","immediate")]
        self.assertEqual([v["calls_left"] for v in vals],[7,6,5])
        self.assertEqual({v["fields"] for v in vals},{7})
        self.assertEqual(vals[-1]["visits"],["S3","S4","D2","S4","S5","S6","D5","H"])
        self.assertAlmostEqual(vals[0]["seconds"]-vals[1]["seconds"],-.04)
        with self.assertRaises(ValueError):
            execute("illegal",body,clocks,6.,6.,.04,0.)
