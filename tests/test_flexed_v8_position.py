"""Finite outcome checks without model calls, private frames or simulator."""
from dataclasses import replace
from hashlib import sha256
from math import inf
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase,skipUnless

from research.flexed_v8.position_choice import (Panel,Timing,Continuation,directions,rank,
                                               scenarios,estimate)
from research.flexed_v8.position_move import proof,reached,verify,menu
from research.flexed_v8.position_move import common_support
from research.flexed_v8.position_choice import transfer_stress
from research.flexed_v8.experience import Sample
from research.flexed_v8.conditional_choice import Prefix
from research.flexed_v8.paired_choice import Plan,Window
from scripts.flexed_v8_field_protocol import controls,study
from scripts.flexed_v8_material_ablation import BodyClock
from scripts.flexed_v8_position_resume import shutdown_prefix


def prepared(warehouse=False):
    cfg=study(81 if warehouse else 82)
    ctrl=controls(cfg)
    S=("S1","S2","S3","S4")
    D=("D4","D3","D2","D1")
    p=Plan(S,D,warehouse,False,True,True,True,False,(),"test",collective=warehouse,gated=True)
    facts={} if warehouse else dict(S1=False,S2=False,S3=False)
    recorded=[dict(n=1,field="extinguisher_present",status="complete",duration=5.,write_s=1.,
                   block=str(i),outcome=[True]) for i in range(4)]
    env=BodyClock(Path("."),cfg["transfer"]["scene"])
    env.visited={k:v for k,v in env.goals.items() if k in S}
    env.frames={k:dict(key=k,received=4.,epoch=env.epoch,sha256=k) for k in S}
    b=NS(facts=facts,schema=ctrl["inspection"],permits=lambda k:k in S)
    r=NS(costs=NS(prior=dict(two_views=recorded),shots=[.2]*4),flight=env,
         epoch=env.epoch,active=lambda:"S4",ledger=b,may_capture=lambda k:k in S+("D4",),
         single_leg=lambda k:k in ("S2","S3","D4"))
    return NS(plan=p,delayed=True,book=b,group=p.next(facts,True),robot=r),ctrl["policy"]


def timing():
    hops={("S4","S2"):6.,("S4","S3"):4.,("S2","H"):6.,("S3","H"):10.,("S4","H"):12.,
          ("D4","H"):12.,("S4","D4"):3.,("S2","D4"):8.,("S3","D4"):4.}
    hops.update({(b,a):v for (a,b),v in hops.items()})
    return {k:Timing(t,t,4,True) for k,t in hops.items()}


def choices(answers,residual):
    w,opt=prepared()
    rows=[Sample(str(i),str(i),residual,(x,)) for i,x in enumerate(answers)]
    f=Window("S4",600.,220.,8,True,True)
    price=Continuation(w,timing(),f,opt,directions(w))
    return rank(price,("W","P","S2","S3"),{"empirical":rows},0.,"W",inf)


class Position(TestCase):
    def test_published_control_has_no_privileged_completion(self):
        from csv import DictReader
        def table(label):
            with Path("docs/FLEXED_V8_POSITION_"+label+".csv").open() as f:
                return list(DictReader(f))
        failure=table("FAILURES")
        self.assertEqual(len(failure)+len(table("MAP")),24)
        self.assertTrue(all(v["calls"]=="0" for v in failure+table("MAP")))
        self.assertFalse({v["run"] for v in failure}&{v["run"] for v in table("MAP")})
        self.assertEqual(sum(int(v["n"]) for v in table("STOPS")),2450)
        self.assertTrue(all(v["variants"]=="1" for v in table("TRANSFER_CHECKS")))
        a,b,c=table("TRANSFER_SOURCE")
        self.assertEqual((a["group"],a["matched_id"],a["accepted"]),("14","False","False"))
        self.assertEqual(len({r["signature"] for r in (a,b,c)}),3)
        for r in table("TRANSFER_UPPER"):
            self.assertGreaterEqual(float(r["seconds"]),float(r["disclosed_future"]))

    def test_new_layout_is_not_an_observed_answer(self):
        w,opt=prepared()
        c=Continuation(w,timing(),Window("S4",600.,220.,8,True,True),opt,directions(w))
        rows=[Sample(str(i),str(i),4.+i,(True,)) for i in range(4)]
        lost=Sample("error","old",3.,(),"unresolved")
        complete=Sample("valid","other",3.,(False,))
        meta=dict(basis="same-visible-prefix",blocks=4,censored=0)
        bank={"empirical":rows,"all-positions":[lost],"matching-camera":rows}
        a,why=transfer_stress(c,bank,meta,True)
        self.assertIsNone(a)
        self.assertEqual(why,"missing-observed-sign")
        self.assertIsNone(transfer_stress(c,bank,dict(meta,censored=1))[0])
        self.assertIsNone(transfer_stress(c,bank,dict(meta,blocks=3))[0])
        old=bank["all-positions"]
        windows,_=transfer_stress(c,dict(bank,**{"matching-camera":rows+[complete]}),meta,True)
        cases=[v[-1] for k,v in windows.items() if k.startswith("unseen-")]
        self.assertEqual(len(cases),8)
        self.assertEqual({x.outcome for x in cases},{(False,),(True,)})
        self.assertEqual({x.duration for x in cases},{x.duration for x in rows})
        self.assertEqual(bank["all-positions"],[lost])
        self.assertEqual(old,[lost])
        self.assertEqual(windows["empirical"],rows)
        self.assertNotIn("all-positions",windows)

    def test_actual_early_action_changes_with_history(self):
        self.assertEqual(choices([True]*8,5.)["selected"],"S2")
        self.assertEqual(choices([False]*8,5.)["selected"],"P")
        self.assertEqual(choices([True]*8,.05)["selected"],"W")

    def test_charge_unused_turn_and_late_receipt(self):
        w,opt=prepared()
        f=Window("S4",600.,220.,8,True,True)
        c=Continuation(w,timing(),f,opt,directions(w))
        self.assertAlmostEqual(c.contact("S2","H",5.,False),12.)
        self.assertAlmostEqual(c.contact("S2","D4",5.,False),14.2)
        self.assertAlmostEqual(c.contact("P","D4",5.,False),5.)
        self.assertAlmostEqual(c.contact("P","D4",2.,False),3.2)
        self.assertAlmostEqual(c.repair("S2"),12.)

    def test_a_repair_budget_is_not_a_valid_reading(self):
        w,opt=prepared()
        frame=Window("S4",600.,220.,8,True,True)
        c=Continuation(w,timing(),frame,opt,directions(w))
        for mode in ("W","P","S3"):
            p=c.evaluate(mode,Sample("failure","block",4.,(),"unresolved"))
            self.assertEqual((p.upper,p.failure_low,p.failure_high),(600.,0.,1.))
        edges=timing()
        del edges["S2","D4"]
        a=Continuation(w,edges,frame,opt,directions(w))
        yes,no=common_support(a,{k:True for k in ("W","P","S3","S2")})
        self.assertEqual(set(yes),{"W","P","S3"})
        self.assertEqual(set(no),{"S2"})

    def test_joint_budget_is_not_a_single_happy_outcome(self):
        w,opt=prepared(True)
        paths=set(directions(w).values())
        self.assertEqual(len(paths),15)
        f=Window("S4",690.,223.7,13,True,True)
        g=Prefix("G",("S3",))
        limits=dict(opt,stall_reserve_s=121.)
        self.assertFalse(proof(paths,f,w.robot,limits,g,inf)["ok"])
        self.assertTrue(proof(paths,replace(f,motion=225.),w.robot,limits,g,inf)["ok"])
        self.assertFalse(proof(paths,replace(f,motion=225.,sends=2),w.robot,limits,g,inf)["ok"])
        self.assertTrue(proof({min(paths,key=len)},f,w.robot,limits,g,inf)["ok"])
        self.assertFalse(proof(paths,f,w.robot,dict(opt,stall_reserve_s=120.),g,inf)["ok"])

    def test_no_access_to_coverage_answers_from_menu(self):
        w,opt=prepared()
        f=Window("S4",600.,220.,8,True,True)
        def eligible():
            return set(menu(w,f,directions(w),dict(opt,stall_reserve_s=121.),timing(),inf))
        self.assertEqual(eligible(),{"W","P","S2","S3"})
        del w.robot.flight.visited["S2"]
        self.assertNotIn("S2",eligible())
        w.robot.flight.frames["S3"]["epoch"]="old"
        self.assertEqual(eligible(),{"W","P"})
        w.robot.single_leg=lambda _:False
        self.assertEqual(eligible(),{"W"})

    def test_recheck_before_issue(self):
        w,_=prepared()
        r=w.robot
        r.current_task=lambda:True
        r.original_measurement_scope=r.timing_scope=NS(parallel=True)
        q=dict(why="measured-survey-stop",at="S4",target="S3",via_pose=r.flight.visited["S3"])
        self.assertTrue(verify(r,q))
        r.timing_scope=NS(parallel=False)
        self.assertFalse(verify(r,q))
        r.timing_scope=r.original_measurement_scope
        r.single_leg=lambda _:False
        self.assertFalse(verify(r,q))
        r.single_leg=lambda _:True
        self.assertFalse(verify(r,dict(q,target="D4")))
        self.assertFalse(verify(r,dict(q,target="H")))
        self.assertFalse(reached(r,"S5"))

    def test_no_post_write_guess_and_keep_ties(self):
        w,opt=prepared()
        hist=w.robot.costs.prior["two_views"]
        rows=[dict(r,field="blocked",write_s=None) for r in hist]
        hist.extend(rows)
        self.assertFalse(scenarios(w,opt,0.)[0])
        for r in rows:
            r["write_s"]=1.
        self.assertTrue(scenarios(w,opt,0.)[0])
        self.assertFalse(scenarios(w,opt,4.1)[0])
        w,_=prepared(True)
        sample=Sample("k","r",4.,(3,2,3,1))
        self.assertEqual(estimate(w.plan,w.book,w.group,"box_count",sample),(True,False,True,False))
        self.assertIsNone(estimate(w.plan,w.book,w.group,"box_count",replace(sample,outcome=(1,3))))

    def test_calibration_refuses_other_geometry_and_weak_edges(self):
        g=prepared()[0].robot.flight.goals
        rec=dict(kind="move",source="S3",target="S4",median_s=4.,high_s=5.,
                 trips=4,layouts=4,indirect=0)
        p=Panel.bind(g,[rec])
        self.assertTrue(p.available(g,4))
        self.assertFalse(p.available(dict(g,S3=dict(g["S3"],x=6.)),4))
        self.assertFalse(p.available(dict(g,H=dict(g["H"],y=-5.)),4))
        self.assertEqual(p.coverage(),Panel.bind(g,[dict(rec,median_s=12.,high_s=17.)]).coverage())
        self.assertFalse(Panel.bind(g,[dict(rec,layouts=3)]).available(g,4))
        self.assertRaises(ValueError,Panel.bind,g,[rec,rec])
        self.assertRaises(ValueError,Panel.bind,g,[dict(rec,high_s=3.)])

    def test_official_shutdown_can_only_append(self):
        first=b"original log\n"
        body=first+b"[rospy.core][INFO] 2026 signal_shutdown [atexit]\n"
        s=sha256(first).hexdigest()
        self.assertEqual(shutdown_prefix(body,s),len(first))
        self.assertRaises(ValueError,shutdown_prefix,b"new"+body,s)
        self.assertRaises(ValueError,shutdown_prefix,first+b"[rospy.core][INFO] different\n",s)
