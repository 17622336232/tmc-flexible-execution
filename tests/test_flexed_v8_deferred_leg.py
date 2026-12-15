"""Strictly local checks for resuming a confirmed and postponed movement."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from research.flexed_v8.arrival import via_observed
from research.flexed_v8.deferred_leg import charge,choice,due,plain_move,route_limit,value
from research.flexed_v8.mobile import State,distance
from research.flexed_v8.read_rejoin import aligned_stops
from research.flexed_v8.referee import read
from scripts.flexed_v8_deferred_leg import approach_history,exercise
from scripts.flexed_v8_row import stops
from scripts.flexed_v8_retry_window import CONFIG,HISTORY,Recheck,TwoLeg,trial
from scripts.flexed_v8_stage_risk import summary

OPT=read(CONFIG)["policy"]
GROUP=("S4","S5")
ORDER=("S1","S2","S3",*GROUP)
START=State(ORDER,dict(S1=False,S2=False,S3=True),"S5",.49,691.,10,3,220.)
CARRY=dict(seconds=493.25,motion=103.,sends=9,complete_front_record=True)
POSES=stops(5)


def unknown():
    e=ValueError("Use a previously observed site")
    e.code="goal_unobserved"
    e.evidence={"map_query_reason":"not_known_free"}
    return e


def profile():
    length=distance(POSES["S5"],POSES["D3"])
    paired=[dict(meters=length,complete=True,forward=5.6,undo=5.7,
                 outward_legs=1,inward_legs=1,group=str(i)) for i in range(4)]
    responses=[dict(meters=6.,width=2,status="use",seconds=6.,owed=1,group=str(i)) for i in range(4)]
    return SimpleNamespace(goals=POSES,prior=dict(confirmed_roundtrips=paired,postponed_fronts=responses))


class Limits(TestCase):
    def test_controller_and_historical_admission_match(self):
        prompt=dict(type="move",goal="D3")
        self.assertTrue(plain_move(prompt))
        self.assertTrue(plain_move(dict(prompt,immediate=False)))
        for cmd in (None,[],dict(prompt,goal=" "),dict(prompt,extra=True),
                    dict(prompt,immediate=True),dict(prompt,immediate=0),dict(prompt,immediate=None)):
            self.assertFalse(plain_move(cmd))

    def test_only_prior_ordinary_records(self):
        for key in ("row-dev23","row-dev24","row-dev00","row-dev100"):
            with self.assertRaisesRegex(ValueError,"future trajectory"):
                approach_history({"sources":{f"{key}/m/private/robot/model_calls.jsonl":"x"}},22)
        support=approach_history({"sources":{"row-pressure01/m/private/robot/model_calls.jsonl":"x"}},22)
        self.assertEqual(support,{"postponed_fronts":[],"confirmed_roundtrips":[]})

    def test_no_new_permission_from_partial_coverage(self):
        self.assertEqual(due(START,GROUP,"D3"),("D3",))
        for target in ("D2","D4","D5",None):
            self.assertFalse(due(START,GROUP,target))
        for fields in (dict(S1=False,S3=True),dict(START.facts,D3="x"),
                       dict(START.facts,S5=True),dict(START.facts,D1="x"),dict(START.facts,S3=1)):
            self.assertFalse(due(replace(START,facts=fields),GROUP,"D3"))
        self.assertFalse(due(START,GROUP[::-1],"D3"))
        self.assertFalse(due(START,("S5",),"D3"))

    def test_reversal_and_retry_and_final_command(self):
        def check(s):
            return charge(s,GROUP,"D3",CARRY,OPT,POSES)
        proof=check(START)
        self.assertTrue(proof["ok"])
        self.assertEqual(proof["alternatives"],32)
        self.assertEqual((proof["motion"],proof["rollback_legs"],proof["sends"]),(211.,4,9))
        for k,n in (("remaining",proof["seconds"]),("motion_left",proof["motion"]),("sends",8)):
            self.assertFalse(check(replace(START,**{k:n}))["ok"])
        self.assertFalse(charge(START,GROUP,"D3",{},OPT,POSES)["ok"])
        self.assertFalse(check(replace(START,age=48.))["ok"])

    def test_prior_observation_and_nominal_finish_can_be_different(self):
        via={k:dict(POSES[k]) for k in ORDER}
        via["S3"]["x"]+=.345
        via["S5"]["x"]-=.02
        order=["S3","S4","S5"]
        start=dict(POSES["D3"],x=POSES["D3"]["x"]-.095)
        route=[]
        def query(goal):
            if goal!= (via[order[len(route)]] if len(route)<3 else POSES["S5"]):
                raise unknown()
        def step(name,p):
            route.append(name)
            return p
        via_observed(start,POSES["S5"],via,query,step,lambda *k,**v:None)
        self.assertEqual(route,["via-S3","via-S4","via-S5"])
        self.assertGreaterEqual(route_limit("D3","S5",ORDER,POSES),len(route)+1)
        self.assertFalse(aligned_stops(SimpleNamespace(visited=via,goals=POSES)))

    def test_transfer_is_explicit_and_reversible(self):
        c=profile()
        def ask(**extra):
            return choice(START,GROUP,"D3",CARRY,c,dict(OPT,**extra),"flexed")
        self.assertEqual(ask()["selected"],"wait")
        self.assertEqual(ask(transfer_deferred_intent=True)["selected"],"resume")
        self.assertEqual(ask(transfer_deferred_intent=True,stress_deferred_undo=True)["selected"],"wait")
        c.prior["postponed_fronts"][0]["status"]="restore"
        self.assertEqual(ask(transfer_deferred_intent=True)["selected"],"wait")
        self.assertEqual(value(replace(START,age=6.),GROUP,"D3",c,OPT)["why"],"insufficient-history")
        c.prior["confirmed_roundtrips"].pop()
        self.assertEqual(ask()["why"],"unsupported-motion")

    def test_risk_exposes_missing_first_answers(self):
        rows=[("g","m",2,"first",3,True,45.),("x","m",2,"last",3,False,5.)]
        table=summary(rows)
        pair={v["stage"]:v for v in table if v["width"]==2}
        self.assertEqual(pair["all"]["failures"],1)
        self.assertEqual(pair["after"]["failures"],0)
        self.assertIsNone(pair["first"]["median"])


class DirectCases(TestCase):
    def test_real_pipeline_does_not_shoot_before_confirmation(self):
        for event in ("confirm","revoke","urgent","omit","different","malformed"):
            omitted=("S4",) if event=="omit" else ()
            d=exercise(OPT,behavior=event,pattern=(True,False),omitted=omitted)
            self.assertTrue(d["complete"])
            self.assertFalse(d["early_photos"])
            self.assertEqual(d["pending"],["D3"])
            label="used" if event=="confirm" else "undone"
            self.assertEqual(d["events"][-1]["event"],"deferred-leg-"+label)
            self.assertEqual(len(d["shutters"]),2)

    def test_no_leg_after_clock_or_permission_change(self):
        for v in (dict(requested=False),dict(behavior="fast"),dict(behavior="tight"),
                  dict(behavior="no-motion"),dict(enabled=False)):
            r=exercise(OPT,**v)
            self.assertTrue(r["complete"])
            self.assertFalse(r["pending"])
        d=exercise(dict(OPT,pause_shown=False,guarded_departure=False))
        self.assertFalse(d["pending"])

    def test_nominal_after_measured_stop_on_a_fresh_retry(self):
        class Indirect(TwoLeg):
            def check(self,point):
                if self.active=="S2" and point==self.goals["S1"]:
                    raise unknown()
                super().check(point)

            def move(self,k,*,single=False,waypoint=None):
                if self.active=="S2" and k=="S1" and not single:
                    def leg(v,p):
                        self.route.append(v)
                        self.active=v[4:]
                        return p
                    via_observed(self.goals["S2"],self.goals[k],self.visited,self.check,leg,lambda *a,**k:None)
                super().move(k,single=single,waypoint=waypoint)
                if k=="S1":
                    self.visited[k]=dict(self.goals[k],x=self.goals[k]["x"]+.02)
        r=trial(dict(HISTORY,adjacent_surveys=[]),(True,)*5,missed=("S1",),method="prefetch",
                delay=.055,flight_type=Indirect,actor_type=Recheck,**dict(OPT,recover_while_reading=True))
        self.assertTrue(r["complete"])
        self.assertEqual(r["order"][:5],["S1","S2","via-S1","S1","S2"])
        self.assertIn((3,"S2"),r["advances"])
