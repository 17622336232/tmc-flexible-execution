from csv import DictReader
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from research.flexed_v8.program_evidence import Slot,timing,Incomparable,terminal,release
from research.flexed_v8.observed_work import ObservedWork,MaterialWork
from scripts.flexed_v8_program_order import order,modes,stimuli,study,controls,SITES
from scripts.flexed_v8_order_receipts import motion


def rows(k):
    with Path("docs/FLEXED_V8_ORDER_"+k+".csv").open() as f:
        return list(DictReader(f))


class Programs(TestCase):
    def test_signal_does_not_set_direction(self):
        for v in ("0010","0000"):
            self.assertEqual(order("batch-asc",v),order("batch-desc",v))
        self.assertNotEqual(order("batch-asc","0110"),order("batch-desc","0110"))
        self.assertEqual(order("immediate","0100"),[["S1"],["S2"],["D2"],["S3"],["S4"]])
        for i,size in enumerate((15,81,16,8,16,81,15),81):
            schema=controls(study(i))["inspection"]
            self.assertEqual(len(list(stimuli(schema))),size)
        self.assertEqual(modes(controls(study(84))["inspection"]),("named",))

    def test_impossible_lookahead_and_extra_home_time(self):
        jobs=[Slot(("S1",),0.,1.,5.,5.,0.),Slot(("D1",),8.,9.,13.,13.,0.),
              Slot(("S2",),15.,17.,20.,20.,0.)]
        m=timing(jobs,[(5.,8.),(13.,15.),(20.,30.)])
        self.assertEqual(m["known_overlap"],2.)
        self.assertEqual(m["max_overlap"],8.)
        self.assertEqual(m["serial"],30.)
        self.assertEqual(m["known"],28.)
        self.assertEqual(m["lower"],22.)
        with self.assertRaises(Incomparable):
            timing(jobs,[(8.5,10.)])
        with self.assertRaises(Incomparable):
            motion([dict(event="move_start",t=1.,key="H")])

    def test_no_unissued_reading_is_a_negative(self):
        spec=controls(study(83))["inspection"]
        early=dict(S1=1,S2=4)
        self.assertEqual(release(spec,SITES,early),{"S1"})
        items={k:dict(object_id=k) for k in early}
        with self.assertRaises(Incomparable):
            terminal(spec,SITES,items,early,dict(outcome="accepted",records=list(items.values())))
        all_sites=controls(study(81))["inspection"]
        self.assertEqual(release(all_sites,SITES,early),set())

    def test_exposure_eligibility_is_opt_in(self):
        w=object.__new__(ObservedWork)
        w.loop=NS(options={},step=5)
        events=[]
        w.robot=NS(log=lambda *a,**kw:events.append(kw))
        w.saved=NS(site="S2",token="original"),object()
        with patch.object(MaterialWork,"on_receipt",return_value="direct"):
            w.on_receipt("S1","S2","D1")
            self.assertTrue(w.saved)
            w.loop.options["onsite_only"]=True
            w.on_receipt("S1","S2","S2")
            self.assertTrue(w.saved)
            w.on_receipt("S1","S2","D1")
            self.assertIsNone(w.saved)
        self.assertEqual(events[0]["exposure"],"original")

    def test_every_frozen_program_is_accounted_for(self):
        a=rows("ARCHIVE")
        self.assertEqual(len(a),88)
        self.assertEqual(sum(v["reason"]=="observed" for v in a),75)
        self.assertTrue(all(int(r["shots"])>=3 for r in a if r["reason"]=="observed"))
        self.assertEqual(sum(int(v["cases"]) for v in rows("PROGRAMS")),3008)
        self.assertEqual(sum(int(v["accepted"]) for v in rows("PROGRAMS")),105)
        paired=[r for r in rows("PAIR") if r["why"]=="matched"]
        self.assertEqual(len(paired),13)
        for v in paired:
            actual=sum(float(v[k]) for k in ("initial","full_instrument","physical","outside"))
            self.assertAlmostEqual(actual-float(v["lead"]),float(v["seconds"]),places=4)
        w=rows("QUESTIONS")
        self.assertEqual(len(w),130)
        self.assertTrue(all(v["compared"]=="True" and v["after"]==v["clock_match"]=="True" for v in w))
        self.assertEqual(sum(x["before"]=="False" for x in w),6)
        self.assertEqual(sum(int(x["onsite_resets"] or 0) for x in w),6)
        self.assertFalse(any(int(x["full"])>=4 and not int(x["incomplete"]) for x in rows("SUPPORT")))
