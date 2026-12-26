"""Counterexamples for trusting clocks, role preferences and layout frequencies."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from research.flexed_v8.conditional_choice import support
from research.flexed_v8.finite_search import reader_id,calibrated,estimate,brier
from research.flexed_v8.task_constraints import bind_relation,TimingScope
from scripts.flexed_v8_body_history import Calendar,events,BodyClock
from scripts.flexed_v8_calendar_control import optimistic
from scripts.flexed_v8_search_boundary import enumeration,cost
from scripts.flexed_v8_dual_frontier import witnessed,offered
from scripts.flexed_v8_dual_support import consistent
from scripts.flexed_v8_stage_control import verified_exposures
from test_flexed_v8_scalar_loop import study,controls,RowRobot,GOALS,Flight,history


class Scope(TestCase):
    def make(self,n,**changed):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path=Path(tmp.name)
        f=Flight(path/"flight")
        f.goals=GOALS
        cfg=study(n)
        c=controls(cfg)
        c["timing_scope"]=replace(c["timing_scope"],**changed)
        r=RowRobot(f,history(),c,path)
        work=dict(coverage="all",finish="H",after_survey=["D1","D2","D3","D4"])
        if n==77:
            work.update(coverage="one",keep_if=dict(asset_id=r.inspection.target))
        elif n==78:
            work.update(detail_if=dict(field="cracked",op="eq",value=True))
        else:
            work.update(keep_if=dict(blocked=False,extinguisher_present=True))
        reply=dict(work=work,action=dict(type="move",goal="S1"))
        return r,reply,cfg["instruction"]

    def test_controller_suggestion_is_not_a_grant(self):
        for n in (77,78,79):
            for authorized in (False,True):
                r,offer,text=self.make(n,independent_follow=authorized)
                plan,late=bind_relation(r,offer,text,typed=True)
                self.assertEqual(plan.follow_open,n!=77 and authorized)
                self.assertFalse(late)
                self.assertEqual(plan.order[0],offer["action"]["goal"])
                self.assertEqual(plan.follow,tuple(offer["work"]["after_survey"]))
                self.assertIsNone(bind_relation(r,offer,text+" Must follow order.",typed=True))
                self.assertIsNone(bind_relation(r,dict(offer,work=dict(offer["work"],on_read="cancel")),text,typed=True))
                self.assertIsNone(bind_relation(r,dict(offer,action=dict(offer["action"],immediate=True)),text,typed=True))
        with self.assertRaises(ValueError):
            TimingScope.issued(text,r.inspection,parallel=True,combine=True,defer=True,independent_follow="true")
        for name in ("parallel","defer"):
            r,offer,text=self.make(78,independent_follow=True,**{name:False})
            result=bind_relation(r,offer,text,typed=True)
            self.assertFalse(result and result[0].follow_open)

    def test_keep_only_same_reader_and_preserve_bootstrap_membership(self):
        r,offer,text=self.make(77)
        schema=r.inspection
        plan,_=bind_relation(r,offer,text,typed=True)
        ledger=[dict(block=str(i),duration=5.+i,write_s=1.,field="identity_match",
                    status="complete",reader=reader_id(schema),n=1,rank=1,outcome=[i<2])
                for i in range(4)]
        bank=dict(events=ledger,reader=reader_id(schema))
        self.assertEqual(calibrated(dict(series=[1]),schema,bank)["series"],[])
        with self.assertRaises(ValueError):
            calibrated({},schema,dict(bank,events=[dict(ledger[0],reader="another")]))
        opts=dict(min_rows=4,require_write=True,balance_layouts=True,resamples=16,finite_search=True)
        first=("S1",)
        def apply(data,age=0.):
            groups,info=support(plan,{},first,"identity_match",data,age,opts)
            calibrated_rows,m=estimate(groups,plan,schema,"identity_match",first,{},age,data,opts,info)
            for key,rows in calibrated_rows.items():
                self.assertEqual([s.key for s in rows],[s.key for s in groups[key]])
            return groups,calibrated_rows,m
        old,changed,m=apply(ledger)
        self.assertEqual(m["search_prior"],"validated-roster")
        self.assertAlmostEqual(m["calibration"]["conditioned"],.25)
        self.assertEqual(len(changed["slow"]),1)
        self.assertEqual(changed["slow"][0].outcome,(False,))
        self.assertEqual(changed["empirical"][0].weight,.5)
        self.assertEqual(changed["empirical"][-1].weight,1.5)
        self.assertIsNone(brier(old["empirical"][:3]*12,4,4))
        self.assertFalse(apply(ledger,5.)[1])
        self.assertEqual(apply(ledger+[dict(ledger[0],reader="other")])[2]["search_prior"],"mixed-shapes")
        self.assertEqual(apply(ledger+[dict(ledger[0],status="timeout",outcome=[])])[2]["search_prior"],"failed-history")
        self.assertEqual(apply(ledger+[dict(ledger[0],status="timeout",outcome=[],write_s=None)])[2]
                         ["search_prior"],"validated-roster")


class Movement(TestCase):
    def test_physical_exposure_is_not_its_issued_image_name(self):
        import json
        with TemporaryDirectory() as tmp:
            env=BodyClock(Path(tmp),"warehouse")
            env.active="D3"
            k=env.photograph()
            file=env.root/"onboard_0003.json"
            file.write_text(json.dumps(dict(env.frames[k],exposure=k)))
            report={"D3":"onboard_0003"}
            self.assertEqual(verified_exposures(env,report,list(report.items())),{"D3":k})
            with self.assertRaises(ValueError):
                verified_exposures(env,report,[])
            file.write_text(json.dumps(dict(env.frames[k],exposure=env.photograph())))
            with self.assertRaises(ValueError):
                verified_exposures(env,report,list(report.items()))

    def test_partial_observations_cannot_certify_the_reverse_order(self):
        self.assertEqual(len(consistent({"S1":True},"D")),16)
        self.assertEqual(consistent({"S1":True,"S2":False,"S3":True},"S"),["1010","1011"])
        data=dict(S1=dict(reading=dict(blocked=False,possible=True,asset_id="b")),
                  D1=dict(fixture=dict(extinguisher_present=True,possible=True)),
                  D2=dict(fixture=dict(extinguisher_present=False,possible=False)),
                  D3=dict(fixture=dict(extinguisher_present=False,possible=False)),
                  S4=dict(reading=dict(blocked=True,possible=False,asset_id="c")))
        ids=tuple("abcd")
        self.assertEqual(witnessed(ids,data,data),set(data))
        for key in data:
            trial=dict(data)
            del trial[key]
            with self.assertRaises(ValueError):
                witnessed(ids,trial,trial)
        for altered in (dict(extinguisher_present=True,possible=False),
                        dict(extinguisher_present=False,possible=True)):
            with self.assertRaises(ValueError):
                witnessed(ids,dict(data,D2=dict(fixture=altered)),data)
        with self.assertRaises(ValueError):
            offered(dict(work=dict(keep_if={"blocked":False})))

    def test_compound_trip_is_not_free_direct_motion(self):
        body=BodyClock(Path("."),"warehouse")
        body.active="S4"
        log=[dict(event="start",goals=body.goals)]
        for k,a,b in (("via-S2",1,5),("D1",6,12)):
            log.extend([dict(event="move_start",key=k,t=a),dict(event="move_end",key=k,t=b)])
        self.assertEqual(list(events(log,body.goals)),[("move","H","D1",10.,2)])
        with self.assertRaises(ValueError):
            list(events(log[:-1],body.goals))
        with self.assertRaises(ValueError):
            list(events(log+[dict(event="move_failure")],body.goals))
        c=Calendar([dict(scene="warehouse",kind="move",source="S4",target="D1",
                   indirect=1,median_s=10.,high_s=13.,layouts=1)],"warehouse")
        c.install(body)
        with self.assertRaises(ValueError):
            body.platform.check_goal(body.goals["D1"])
        self.assertTrue(body.platform.check_goal(body.goals["S2"]))
        body.move("D1")
        self.assertEqual(body.motion,10.)
        self.assertEqual(c.stats["sparse"],1)
        self.assertEqual(body.action_clock("photo","D1","D1"),.27)
        self.assertEqual(c.stats["fallbacks"],1)

    def test_typefly_bound_is_the_full_executable_prefix(self):
        row=dict(complete=True,elapsed=40.,overlap=1.5,best_first_s=38.)
        self.assertEqual(optimistic(["v('S1');","v('S2');","p('S1|S2');"],row),35.5)
        self.assertEqual(optimistic(["_1=i('S1');","i('D1');"],row),38.)
        self.assertIsNone(optimistic([],dict(complete=False)))
        with self.assertRaises(ValueError):
            optimistic(["v('S1');","i('D1');"],row)

    def test_roster_complete_order_and_no_window(self):
        order=("S1","S2","S3","S4")
        self.assertEqual(len(set(enumeration(order))),54)
        goals=BodyClock(Path("."),"campus").goals
        self.assertEqual(len({cost(order,p,"S2",(4.,4.),goals) for p in enumeration(order)}),1)
        with self.assertRaises(ValueError):
            cost(order,"GGGG","S1",(4.,2.),goals)
