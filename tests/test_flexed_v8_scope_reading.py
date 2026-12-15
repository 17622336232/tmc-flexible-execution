"""A camera can describe pending work without changing its authority."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from test_flexed_v8_timing_protocol import make


class SharedReader(TestCase):
    def test_unasked_scope_must_be_exact_and_cannot_erase_a_new_obligation(self):
        from research.flexed_v8.task_constraints import scoped_measurements
        from research.flexed_v8.dual_sensor import PairLedger
        from time import monotonic
        for n in (47,48,49,50):
            with TemporaryDirectory() as d:
                cfg,_,r=make(Path(d),n)
                r.move("S1")
                view,_=r.observe()
                book=r.ledger
                schema=book.schema
                pic="measure"
                shown={pic:view}
                q=[dict(view="S1",object_id="S1",field=schema.name("S1"),image_id=pic)]
                if getattr(schema,"single_target",False):
                    value={"asset_id":schema.target,"possible":True}
                else:
                    value=False if schema.first=="blocked" else 1
                record=dict(facts={schema.name("S1"):value},object_id="S1",evidence_image_id=pic)
                missing=["S2","S3","S4"]
                raw=dict(records=[record],incomplete=missing,note="Other views have not returned")
                def validate(reply):
                    filtered=scoped_measurements(reply,q,book,shown)
                    return PairLedger.matches_question(book,filtered,q,shown)
                self.assertFalse(PairLedger.matches_question(book,raw,q,shown))
                self.assertTrue(validate(raw))
                for bad in (None,["S1"],["S2","S3"],missing+["S4"],"S2",[False],missing+["S1"]):
                    self.assertFalse(validate(dict(raw,incomplete=bad)))
                for bad in (dict(note=False),dict(records=[]),dict(action={}),dict(status="cancel"),
                            dict(work=None),dict(report={}),dict(stop=True)):
                    self.assertFalse(validate(dict(raw,**bad)))
                for bad in (dict(evidence_image_id="other"),dict(object_id="S2"),dict(facts={}),
                            dict(uncertain=True),dict(facts={schema.name("S1"):None})):
                    self.assertFalse(validate(dict(raw,records=[dict(record,**bad)])))
                self.assertFalse(book.rows)
                out=scoped_measurements(raw,q,book,shown)
                self.assertEqual(out,{"records":[record]})
                self.assertIn("incomplete",raw)
                self.assertEqual(book.accept(out,shown,monotonic()),["S1"])
                self.assertFalse(book.permits("H"))
                left={v.name for v in book.outstanding}
                if n==49:
                    self.assertEqual(left,set(missing))
                else:
                    self.assertIn("D1",left)

class PriceIdentities(TestCase):
    def test_signal_and_estimation_clock_are_independent(self):
        from research.flexed_v8.conditional_choice import support,reservation_basis
        from test_flexed_v8_timing_protocol import clock
        rows=[dict(v,write_s=2. if i<2 else None)
              for i,v in enumerate(clock("cracked",[False,True,False,False,True,False],6))]
        opt=dict(require_write=True,use_older_clocks=True,min_rows=4,resamples=4)
        self.assertTrue(reservation_basis(rows,"cracked",1,opt))
        hist,note=support(None,{},("S1",),"cracked",rows,5.,opt)
        self.assertEqual(note["age_from"],"reservation")
        self.assertEqual({v.duration for v in hist["empirical"]},{6.})
        for i in (2,3):
            rows[i]["write_s"]=1.5
        self.assertFalse(reservation_basis(rows,"cracked",1,opt))
        hist,note=support(None,{},("S1",),"cracked",rows,5.,opt)
        self.assertFalse(hist)
        self.assertEqual(note["age_from"],"local-write")
        self.assertFalse(reservation_basis(rows[:2],"cracked",1,opt))

    def test_intervals_keep_exact_service_on_both_sides_of_each_boundary(self):
        from math import isclose
        from research.flexed_v8.conditional_choice import Calendar,Prefix,score_cell,price_cell
        from research.flexed_v8.experience import Sample
        from research.flexed_v8.paired_choice import Window
        from research.flexed_v8.task_constraints import partial_plan
        from test_flexed_v8_timing_protocol import proposal,clock
        from bisect import bisect_left
        with TemporaryDirectory() as d:
            cfg,settings,r=make(Path(d),39,history=clock("box_count",[1,2,4,3,2,4]))
            plan=partial_plan(r,proposal(r.inspection),cfg["instruction"])
            opts=settings["policy"]
            ref=Prefix("W")
            for H in (4.,20.,65.,120.,720.):
                cal=Calendar(plan,r.inspection,Window("S1",H,200,12,True),r.costs,opts,.5)
                for active in (Prefix("P",("D1",)),Prefix("G",("S2",)),Prefix("P+G",("D1","S2"))):
                    route=(("S1",),("D1",),("S2",))
                    links={():{("D1",):"S2"}}
                    states=[(route,route,())]
                    cuts=sorted(cal.knots(ref)+cal.knots(active))
                    cells={}
                    times={x+step for x in cuts for step in (0.,-.001,.001) if x+step>=0}
                    for dt in sorted(times,reverse=True):
                        for status in ("complete","unresolved","censored"):
                            sample=Sample("a","b",dt+cal.age,(2,),status)
                            dtp=sample.duration-cal.age
                            key=bisect_left(cuts,dtp)
                            if key not in cells:
                                cells[key]=tuple(score_cell(cal,ref,active,states,links,links,dtp))
                            gain,risk,loss=price_cell(cells[key],sample,dtp,cal.frame,opts["service_bound"])
                            left,right=[links[()],0.],[links[()],0.]
                            x=cal.price(ref,route,sample,examine=left)
                            y=cal.price(active,route,sample,examine=right)
                            old_loss=(max(0.,left[1]-right[1]) if not x.failure_high and not y.failure_high else 0.)
                            old=x.lower-y.upper-old_loss
                            self.assertTrue(isclose(gain,min(old,(1.-cal.exposure_risk(route[1:]))*old),
                                                    rel_tol=1e-12,abs_tol=1e-12))
                            self.assertEqual(risk,y.failure_high-x.failure_low)
                            self.assertEqual(loss,old_loss)

    def test_equipment_permission_and_public_vocabulary(self):
        from scripts.flexed_v8_material_protocol import SHARED_GROUPS,trial,controls
        from research.flexed_v8.inspection_referee import expected,item,released
        from research.flexed_v8.relation_terms import verified
        cfg=trial(SHARED_GROUPS[0])
        sensor=controls(cfg)["inspection"]
        self.assertTrue(verified(dict(field="cracked",op="eq",value=True),sensor))
        self.assertFalse(verified(dict(field="cracked",op="eq",value=1),sensor))
        self.assertIn("提前拍摄",sensor.card())
        self.assertIn("铭牌",sensor.card())
        self.assertNotIn("seed",sensor.card())
        self.assertEqual(expected(cfg,[dict(cracked=False),dict(cracked=True,identity="test")]),
                         {"S1":False,"S2":True,"D2":"test"})
        self.assertFalse(released("cracks",1))
        self.assertTrue(released("cracks",True))
        row=dict(object_id="S2",facts=dict(cracked=False),evidence_image_id="test")
        self.assertEqual(item(row,("S1","S2"),"cracks"),("S2",False,"test"))
        self.assertIsNone(item(dict(row,object_id="D2"),("S1","S2"),"cracks"))
        with TemporaryDirectory() as d:
            _,_,r=make(Path(d),51)
            self.assertFalse(r.may_capture("D1"))
            r.move("S1")
            r.observe()
            self.assertTrue(r.may_capture("D1"))
            self.assertFalse(r.ledger.permits("D1"))
            self.assertFalse(r.may_capture("D2"))
