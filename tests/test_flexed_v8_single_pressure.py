from csv import DictReader
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase,skipUnless

from research.flexed_v8.single_pressure import bind,exact,supported,identity
from research.flexed_v8.paired_choice import Plan
from scripts.flexed_v8_single_control import FROZEN
from scripts.flexed_v8_single_replay import recovered,movement
from scripts.flexed_v8_live_slots import controls,study
from scripts.flexed_v8_mixed_history import occupancy


def series(first):
    one=dict(duration=[7.,45.],write_s=[2.,None],observations=[
        dict(scope="instrument",status="complete",outcome=[False]),
        dict(scope="instrument",status="timeout",outcome=[])])
    return dict(field=first,block="a",each=[one],together=[])


class KeepOriginal(TestCase):
    def test_different_protocols_with_a_shared_label_do_not_supply_the_same_data(self):
        campus,pair,target=[controls(study(n))["inspection"] for n in (82,86,84)]
        self.assertNotEqual(identity(campus),identity(pair))
        bank=dict(series=[series("blocked"),series("reading")])
        hashes={"blocked":identity(campus),"reading":identity(pair)}
        def history(s):
            return bind(bank,s,hashes,"gpt-6.1-terra","medium")
        self.assertIsNone(history(target))
        self.assertIsNone(bind(bank,campus,hashes,"gpt-6.1-terra","max"))
        panel=history(campus)
        self.assertEqual([i["status"] for i in panel.rows],["complete","timeout"])
        v=NS(cache={},read_cache={},front_cache={},role_centers={},
             prior=dict(two_views=[dict(field="box_count",n=4)],exact_primary=panel))
        self.assertIsNone(exact(v,pair,"blocked"))
        self.assertIsNone(exact(v,campus,"cracked"))
        self.assertEqual(len(exact(v,campus,"blocked").prior["two_views"]),3)
        self.assertEqual(len(v.prior["two_views"]),1)

    def test_a_veto_never_replaces_a_known_destination(self):
        p=Plan(("S1","S2","S3","S4"),("D1","D2","D3","D4"),False,False,
              True,True,True,False,(),"e")
        f=dict(S1=False,S2=False,S3=False)
        r=dict(selected="P",target="D4",why="paired-bound",alternatives=["P"],
               proof=dict(ok=True),scores={"P":dict(accepted=True)})
        def eligible(plan=p,facts=f,decision=r):
            return supported(plan,facts,("S4",),"S4",decision)
        self.assertTrue(eligible())
        self.assertFalse(eligible(facts=dict(f,S1=True)))
        self.assertFalse(eligible(facts=dict(S1=False)))
        self.assertFalse(eligible(plan=replace(p,named=True)))
        for choice in (dict(selected="G"),dict(selected="W"),dict(target="D2"),dict(proof={}),
                       dict(alternatives=["P","G-defer"])):
            self.assertFalse(eligible(decision=dict(r,**choice)))

    def test_motion_may_include_native_markers_and_clock_cutoff(self):
        q=[dict(event="move_start",t=1.,key="S1"),dict(event="native_stop",t=4.),
           dict(event="measured_hover",t=5.),dict(event="move_end",t=6.,key="S1"),
           dict(event="camera_start",t=7.,key="S1"),dict(event="camera_end",t=8.,key="S1")]
        self.assertEqual(occupancy(q,2.,7.5),4.5)
        times=[]
        book=NS(update=lambda a,b,t,*args:times.append(t))
        self.assertEqual(movement(book,q,6.5),(5.,"S1",set()))
        self.assertEqual(times,[5.])
        with self.assertRaises(ValueError):
            movement(book,q,5.5)

    def test_no_hindsight(self):
        with open("docs/FLEXED_V8_SINGLE_CELLS.csv") as file:
            table=list(DictReader(file))
        self.assertEqual(len(table),180)
        self.assertEqual(sum(int(x["veto"]) for x in table),64)
        grouped={}
        for r in table:
            before=r["task"],r["mask"][:3],r["clock"]
            self.assertEqual(grouped.setdefault(before,r["veto"]),r["veto"])
        self.assertTrue(any(int(r["lost_early"]) for r in table))
        with open("docs/FLEXED_V8_SINGLE_PRESSURE.csv") as file:
            for r in DictReader(file):
                if r["task"]!="85" and r["clock"]==r["condition"]=="all":
                    self.assertLess(float(r["gain"]),-.4)
                    self.assertGreater(float(r["motion_saved"]),1.)

    @skipUnless(FROZEN.exists(),"Historical model clocks are private")
    def test_archived_quote_reproduces_at_logged_age(self):
        rows=recovered()
        self.assertEqual([r["task"] for r in rows],[82,85,85,86])
        self.assertEqual([r["both"] for r in rows],["W"]*4)
        for r in rows:
            self.assertAlmostEqual(r["from_write"]+r["submitted_s"],r["from_send"])
