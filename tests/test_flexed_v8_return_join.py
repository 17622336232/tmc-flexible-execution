"""The decision must survive its own actuator, history and evidence audit."""
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8.return_join import benefit
from research.flexed_v8.mobile import resolve_station
from research.flexed_v8.packet_stage import selection
from scripts.flexed_v8_rejoin_controls import check
from test_flexed_v8_role_timing import corpus,Costs,POSES
from test_flexed_v8_packet_stage import S,CARRY,OPT


def history():
    h=corpus()
    h["release_routes"]={"6":{k:dict(min=v,max=v,groups=5) for k,v in
              (("S6>S4",5.4),("S4>S6",5.5),("S6>D6",2.8),("S4>D6",5.6))}}
    h["return_instructions"]=[dict(group=str(i),duration=6.5,source="mobile",
                prior_command="D3",branch="same") for i in range(6)]
    return h


class Continuation(TestCase):
    def test_history_is_qualified_and_price_depends_on_elapsed_time(self):
        opt=dict(OPT,rejoin_on_reply=True)
        h=history()
        def pick(age=0.,**options):
            return selection(replace(S,age=age),"D3","S4",Costs(POSES,h),dict(opt,**options),CARRY,"flexed")
        self.assertEqual(pick()["selected"],"stage")
        self.assertEqual(pick(5.3)["selected"],"wait")
        self.assertEqual(pick(return_join_extra_failure=1.e-5)["selected"],"wait")
        h["return_instructions"][0].update(branch="changed",target="D6")
        self.assertGreater(pick()["estimate"]["gain"],pick(disable_redirection=True)["estimate"]["gain"])
        h["return_instructions"][0].update(prior_command=None)
        self.assertEqual(pick()["why"],"unverified-postponement")
        h["return_instructions"]=h["return_instructions"][1:3]*4
        self.assertEqual(pick()["why"],"insufficient-layouts")
        self.assertEqual(benefit(S,"S4",{},opt)["why"],"no-tail-receipts")

    def test_direction_change_needs_actual_command_and_released_fields(self):
        h=history()
        for name in ("follow","coordinate","changed-map","withdraw","local","urgent","missing"):
            v=check(h,name)
            self.assertTrue(v["complete"],v)
            self.assertNotIn("rejected",v)
            if name in ("follow","coordinate"):
                self.assertEqual(v["order"][6:8],["via-S4","D6"])
                self.assertEqual(v["applied"],["D6"])
                self.assertTrue(v["audit"][0]["delivered"])
            else:
                self.assertEqual(v["order"][6:8],["via-S4","S6"])
                self.assertFalse(v["applied"])
        self.assertEqual(check(h,"follow",redirect=False)["order"][6:9],["via-S4","S6","D6"])

    def test_do_not_charge_physical_adoption_to_a_later_retake(self):
        for x in ("reissue","twice"):
            v=check(history(),x)
            self.assertTrue(v["complete"])
            self.assertEqual(v["applied"],["D6"])
            self.assertFalse(v["audit"][0]["delivered"])
        v=check(history(),"in-flight")
        self.assertFalse(v["complete"])
        self.assertEqual(v["calls"],3)
        self.assertFalse(v["applied"])
        self.assertIn("unconfirmed movement",v["error"])

    def test_pose_resolution_tolerance_uniqueness_and_numbers(self):
        p=POSES["D6"]
        self.assertEqual(resolve_station(dict(p,x=p["x"]+.01),POSES),"D6")
        self.assertIsNone(resolve_station(dict(p,x=p["x"]+.07),POSES))
        self.assertIsNone(resolve_station(p,dict(POSES,duplicate=p)))
        self.assertIsNone(resolve_station(dict(p,x=False),POSES))
class RenewAfterMovement(TestCase):
    def test_never_spend_a_return_or_newly_triggered_work_twice(self):
        from itertools import product,permutations
        from research.flexed_v8.return_join import renew
        def distance(a,b):
            return 0 if a==b else abs(int(a[-1])-int(b[-1]))+1
        n=0
        for bits in product((True,False),repeat=6):
            due=["D%d"%(i+1) for i,b in enumerate(bits) if b]
            for here,k in permutations(due,2):
                state=replace(S,at=here,facts=dict(zip(S.order,bits)))
                selected=renew(state,k,OPT,3)
                rest=[p for p in due if p!=here]
                high=0
                for order in permutations(rest):
                    for lost in [False,True]:
                        route=[here,k]+([here] if lost else [])+list(order)
                        count=sum(distance(x,y) for x,y in zip(route,route[1:]))
                        high=max(high,count)
                        n+=1
                self.assertGreaterEqual(selected["motion"],high*OPT["move_bound"]+OPT["home_bound"])
                self.assertEqual(selected["sends"],len(due)+3)
                if selected["ok"]:
                    for field,key in (("motion_left","motion"),("remaining","seconds"),("sends","sends")):
                        limit=selected[key]-int(field=="sends")
                        self.assertFalse(renew(replace(state,**{field:limit}),k,OPT,3)["ok"])
        self.assertEqual(n,15660)

    def test_renewed_turn_keeps_missing_responses_unresolved(self):
        from research.flexed_v8.return_join import protected_choice
        opt=dict(OPT,rejoin_on_reply=True,renew_return_budget=True)
        s=replace(S,at="D4",facts=dict(S.facts,S4=True,S5=False,S6=True))
        choice=dict(target="D6",selected="backtrack",compute_s=.001,proof=dict(ok=True))
        pick=protected_choice(s,choice,opt,3)
        self.assertEqual(pick["selected"],"backtrack")
        self.assertEqual(pick["proof"]["sends"],7)
        for other in (replace(s,facts=S.facts),replace(s,remaining=420.),replace(s,sends=6),
                        replace(s,motion_left=50.),replace(s,age=48.)):
            self.assertEqual(protected_choice(other,choice,opt,3)["selected"],"wait")
        self.assertEqual(protected_choice(s,choice,OPT,3)["selected"],"wait")
