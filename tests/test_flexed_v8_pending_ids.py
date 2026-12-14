"""Causal action check while the ID reader works on two older photographs."""
from dataclasses import replace
from itertools import product
from unittest import TestCase

from research.flexed_v8.detail_pair import layouts
from research.flexed_v8.pair_transit import bound
from test_flexed_v8_detail_pair import released,OPT
from test_flexed_v8_omission import missed


def explicit(order,via,plans,misses,opt):
    """Enumerate each actual repair sequence. Do not use the repair bound."""
    def hops(a,b):
        if a==b:
            return 0
        return max(1,abs(int(a[1:])-int(b[1:]))+int(b.startswith("D")))
    def walk(at,j,left):
        if j==len(plans):
            return 0
        stops=plans[j]
        used=0
        if j:
            for pos in stops:
                used+=hops(at,pos)
                at=pos
        peak=0
        for losses in range(left+1):
            for checks in product(stops,repeat=losses):
                extra=0
                pos=at
                for k in checks:
                    extra+=hops(pos,k)
                    pos=k
                peak=max(peak,extra+walk(pos,j+1,left-losses))
        return peak+used
    leg_count=1+hops(via,order[1])+walk(order[1],0,misses)
    m,p,q,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    # Include restoring the old pose before all repairs, all releases,
    # and a final H confirmation even after earlier submission consent.
    motions=leg_count*m+h
    budget=len(plans)+misses
    elapsed=leg_count*(m+c)+(len(order)-1+misses)*(p+c)+(budget+1)*(q+c)+h+4*c
    return motions,elapsed,budget


class FlightBudget(TestCase):
    def test_all_ordered_omissions_and_resource_edges(self):
        seen=0
        for bits in product((0,1),repeat=6):
            if sum(bits)<3:
                continue
            src=released([i+1 for i,b in enumerate(bits) if b])
            order=src.work()
            first,second,target=order[:3]
            ways=[target]+["S"+str(i) for i in range(int(target[1:])+1,int(second[1:]))]
            for plan in layouts(order):
                if len(plan[0])!=2:
                    continue
                for via in ways:
                    for n in range(4):
                        m,t,q=explicit(order,via,plan,n,OPT)
                        state=replace(src,at=second,remaining=t+.001,motion_left=m+.001,sends=q)
                        args=first,second,target,via,plan[1:],OPT,n
                        w=bound(state,*args)
                        self.assertTrue(w["ok"],(w,m,t,q))
                        self.assertAlmostEqual(t,w["seconds"])
                        self.assertEqual((m,q),(w["motion"],w["sends"]))
                        for alt in (replace(state,remaining=t),replace(state,motion_left=m),
                                replace(state,sends=q-1),replace(state,facts={**state.facts,"S"+target[1:]:False})):
                            self.assertFalse(bound(alt,*args)["ok"])
                        seen+=1
        self.assertGreater(seen,360)

    def test_recheck_is_not_an_extra_permission(self):
        u=replace(released(range(1,7)),at="D5",remaining=640.,sends=6,motion_left=210.)
        book=(("D4","D3"),("D2","D1"))
        def allow(state=u,via="D4",tail=book):
            return bound(state,"D6","D5","D4",via,tail,OPT,3)
        self.assertTrue(allow()["ok"])
        self.assertFalse(allow(via="S1")["ok"])
        self.assertFalse(allow(tail=())["ok"])
        self.assertFalse(allow(replace(u,age=OPT["service_bound"]))["ok"])
        self.assertFalse(allow(replace(u,shutter=False))["ok"])

    def test_advance_when_both_confirm_and_restore_on_omission(self):
        t=missed((),.055,pair_motion=True)
        self.assertTrue(t["delivered"],t)
        self.assertEqual(t["pair_steps"],[("id-leg-continued","D5","D4","D4"),
                                           ("id-leg-continued","D3","D2","D2")])
        no_signal=missed((),0.,pair_motion=True)
        self.assertFalse(no_signal["pair_steps"])
        self.assertEqual(no_signal["route"],t["route"])
        for missing in (("D6",),("D5",),("D6","D5"),("D4","D3","D2")):
            t=missed(missing,.055,pair_motion=True)
            self.assertTrue(t["delivered"],t)
            self.assertEqual(t["sent"],11+len(missing))
            self.assertEqual(t["omitted"],len(missing))
            self.assertIn("id-leg-restore",[r[0] for r in t["pair_steps"]])
            self.assertEqual(t["route"][-1],"H")
class ExplicitLeg(TestCase):
    def test_arrival_before_physical_launch_with_unfinished_callback(self):
        from scripts.flexed_v8_late_pairs import overlapping_update
        from research.flexed_v8.referee import read
        from test_flexed_v8_detail_route import OnlineEvidence
        h=OnlineEvidence().histories()
        r=overlapping_update(h,read("config/flexed_v8_pressure_05.json")["policy"])
        self.assertEqual(r["cancelled"],[8])
        self.assertTrue(r["complete"])
        self.assertEqual(r["reached"][6:],["D6","D5","D4","D3","D2","D1","H"])

    def test_late_signal_during_pose_read_cannot_start_command(self):
        from types import SimpleNamespace as Obj
        from unittest.mock import patch
        from scripts import flexed_v8_row as robot
        from research.flexed_v8.pair_transit import Superseded
        events=[]
        flight=Obj(platform=None,event=lambda *a,**kw:events.append("command"),
                   provisional_guard=lambda:events==[],motion=1.)
        with patch.object(robot,"pose",lambda p:events.append("arrival")),patch.object(robot,"flat",lambda p:p):
            with self.assertRaises(Superseded):
                robot.Flight.leg(flight,"D4",{})
        self.assertEqual(events,["arrival"])
        self.assertEqual(flight.motion,1.)

    def test_permission_is_an_independent_current_answer(self):
        from research.flexed_v8.intent import Intention
        from test_flexed_v8_survey_loop import SITES,SURVEY
        plan=dict(SURVEY,on_pair="released_pair",on_order="any_released",on_owed="on_return")
        base=Intention().update(SITES,dict(work=plan),{},False)
        self.assertFalse(base.on_pair_leg)
        grant=base.update(SITES,dict(work=dict(plan,on_pair_leg="released_leg")),{},False)
        self.assertTrue(grant.on_pair_leg)
        self.assertEqual(grant.update(SITES,{}, {},False),grant)
        for tag in ("on_order","on_owed","on_pair","on_pair_leg"):
            gone=grant.update(SITES,dict(work=dict(plan,**{tag:"cancel"})),{},False)
            self.assertFalse(gone.on_pair_leg)
            self.assertFalse(gone.update(SITES,dict(work=plan),{},False).on_pair_leg)

    def test_live_flight_and_reversal_wait_for_command(self):
        from scripts.flexed_v8_late_pairs import late
        from research.flexed_v8.referee import read
        from test_flexed_v8_detail_route import OnlineEvidence
        h=OnlineEvidence().histories()
        p=read("config/flexed_v8_pressure_05.json")["policy"]
        self.assertFalse(late(h,p,delay=.06)["visits"])
        self.assertFalse(late(h,dict(p,pair_motion=False),leg=True,delay=.06)["visits"])
        self.assertFalse(late(h,p,leg=True,delay=0.)["visits"])
        yes=late(h,p,leg=True,delay=.06)
        self.assertTrue(yes["complete"])
        self.assertEqual([v for k,t,v in yes["visits"] if k=="id-leg-continued"],["D4","D2"])
        for kind in ("on_order","on_owed","on_pair","on_pair_leg","immediate"):
            no=late(h,p,leg=True,delay=.06,change=kind)
            self.assertEqual(no["visits"][:2],[("id-leg-start",8,"D4"),("id-leg-restore",8,"D4")])
        restored=late(h,p,leg=True,delay=.06,change="restore-via")
        self.assertTrue(restored["complete"])
        self.assertEqual(restored["reached"][8:11],["D4","via-S5","D5"])
        for missed in (("D6",),("D5","D6")):
            q=late(h,p,missed,leg=True,delay=.06)
            self.assertEqual(q["visits"][1],("id-leg-restore",8,"D4"))
            self.assertTrue(q["complete"])

    def test_pending_two_final_ids_cannot_authorize_an_extra_retake(self):
        from unittest.mock import patch
        from research.flexed_v8.referee import read
        from scripts import flexed_v8_attached_controls as control
        from test_flexed_v8_pending_evidence import history
        p=read("config/flexed_v8_pressure_05.json")["policy"]
        original=control.Respond.__init__
        for leg in (False,True):
            def allow(obj,*args,**kwargs):
                original(obj,*args,**kwargs)
                obj.scope["on_pair"]="released_pair"
                if leg:
                    obj.scope["on_pair_leg"]="released_leg"
            with patch.object(control.Respond,"__init__",allow):
                for i in (2,3):
                    q=control.run(history(),i,mode="advance",**p)
                    self.assertTrue(q["complete"] and q["found"])
                    self.assertNotIn(q["sends"]-1,[s for s,_ in q["advances"]])
                    self.assertEqual(q["route"][-2:],[q["questions"][-1][-1],"H"])

    def test_transport_loss_preserves_exception_and_checks_undo(self):
        from types import SimpleNamespace as Obj
        from threading import Event
        from unittest.mock import patch
        from research.flexed_v8 import pair_transit
        signal=Event()
        returned=Event()
        def ask():
            signal.set()
            returned.wait(timeout=2.)
            raise TimeoutError("Test lost connection")
        def move(*args):
            returned.set()
            return "in-flight"
        m=Obj()
        with patch.object(pair_transit,"candidate",move),patch.object(pair_transit,"settle") as settle:
            with self.assertRaises(TimeoutError):
                pair_transit.pending("loop",m,ask,signal,"order",{},{"a":1})
            settle.assert_called_once_with("loop","in-flight",None,{"a":1},"order")
            self.assertIsNone(m.dispatch_signal)
