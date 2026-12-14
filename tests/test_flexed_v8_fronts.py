"""No simulator or real request. Public static state and accounting."""
from dataclasses import replace
from unittest import TestCase
from research.flexed_v8.frontier_batches import catalogue,forecast,due
from research.flexed_v8.survey_pair import bundle_block
from test_flexed_v8_sweep import S,OPT
from test_flexed_v8_detail_pair import photo
from test_flexed_v8_survey_loop import POSES
from scripts.flexed_v8_mobile_pairs import view


OPT=dict(OPT,flexible_width=True)


class Admission(TestCase):
    def test_exact_few_choices(self):
        cases=catalogue(S,OPT)
        self.assertEqual(len(cases),24)
        valid={tuple(map(len,v["packets"])):(v["seconds"],v["motion"],v["sends"]) for v in cases if v["ok"]}
        self.assertEqual(valid,{(1,2,3):(702.5,166.,13),(1,3,2):(702.5,166.,13),
                                (2,2,2):(707.5,166.,13),(3,3):(697.25,166.,12)})
        self.assertFalse(any(v["ok"] for v in catalogue(replace(S,sends=11),OPT)))
        self.assertFalse(catalogue(replace(S,age=.1),OPT))
        self.assertTrue(all(not p["ok"] for p in catalogue(replace(S,motion_left=166.),OPT)))
        plan=next(v for v in cases if list(map(len,v["packets"]))==[1,2,3])
        self.assertFalse(due(plan,OPT,0,remaining=702.5,motion=225.,slots=12,pending=True)["ok"])
        self.assertTrue(due(plan,OPT,0,remaining=702.51,motion=225.,slots=12,pending=True)["ok"])
        full=due(plan,OPT,1,remaining=650.,motion=219.,slots=12,carried=2)
        owed=due(plan,OPT,1,remaining=650.,motion=219.,slots=12,carried=1)
        self.assertAlmostEqual(owed["seconds"]-full["seconds"],21.5)
        self.assertEqual(owed["motion"]-full["motion"],9.)

    def test_clock_crossover(self):
        def pay(t):
            return forecast((1,2,3),[4.]*5,[.4]*6,lambda i,n:t)["seconds"]
        self.assertAlmostEqual(pay(5.),8.8+13.2+5.)
        self.assertAlmostEqual(pay(15.),45.)
        self.assertRaises(ValueError,forecast,(1,3,2),[1.]*5,[.1]*5,lambda i,n:3.)

    def test_authorized_triad(self):
        anchor=view(photo("H",1.))
        frames=[dict(photo(k,t),image_id=k+"a") for k,t in (("S1",2.),("S2",3.),("S3",4.))]
        p=dict(current_image_id=frames[0]["image_id"],view_history=[anchor,view(frames[0])],
               scene_conditions=dict(service_poses=POSES,dynamic=False,state_version="same"),
               geometry=dict(POSES["S1"],station="S1",position=frames[0]["position"]),
               execution_clock=dict(elapsed_seconds=5.,remaining_seconds=55.),records=[])
        def send(data=p,shots=frames):
            return bundle_block(data,shots,frames[-1],S.order,S.order,4.,anchor)
        msg=send()
        self.assertEqual(len(msg["recent_images"]),3)
        self.assertEqual([x["station"] for x in msg["pending_surveys"]],["S1","S2","S3"])
        for bad in (dict(frames[1],epoch="stale"),dict(frames[1],key="D2"),dict(frames[1],image_id="S1a"),
                    dict(frames[1],camera_begin=1.),dict(frames[1],ros_stamp=1.)):
            self.assertRaises(ValueError,send,shots=[frames[0],bad,frames[-1]])
        self.assertRaises(ValueError,send,dict(p,records=[dict(object_id="S3")]))
class PrefixTurn(TestCase):
    def test_immediate_omission_is_paid_before_renewal(self):
        from types import SimpleNamespace as Obj
        from unittest.mock import patch
        from research.flexed_v8 import sweep_runtime as run
        cost=next(p for p in catalogue(S,OPT) if list(map(len,p["packets"]))==[3,3])
        events=[]
        clock=[0.]
        r=Obj(log=lambda e,**d:events.append(dict(event=e,**d)),
              active=lambda:"S3",intent=Obj(on_owed=True),fresh=lambda:True,
              motion_limit=240,execution_deadline_monotonic=650.,
              flight=Obj(motion=20.),scene={"catalog":{"scene_conditions":{"dynamic":False}}})
        loop=Obj(robot=r,options=OPT,ledger=Obj(offer=S.order,conflict=None,violations=[],
                  facts={"S1":False,"S2":False}),step=2,held=(photo("S1",1.),{}),releases=[],
                  model=Obj(calls=2,request_budget=Obj(limit=14)))
        job=loop.sweep=run.VariableBooking(loop,S,cost)
        job.batch=[loop.held,(photo("S2",2.),{}),(photo("S3",3.),{})]
        job.staged=[]
        def take(owner,item):
            clock[0]+=6.25
            return photo("S3",4.),{}
        with patch.object(run,"spare",take),patch.object(run,"monotonic",lambda:clock[0]):
            self.assertTrue(due(cost,OPT,1,remaining=650.,motion=220.,slots=12,carried=0)["ok"])
            job.answer(loop,{"action":{"type":"move","goal":"S4"}},r.intent,"S4")
        self.assertEqual(clock[0],6.25)
        self.assertEqual(events[0]["proof"]["seconds"],647.75)
        self.assertFalse(events[0]["proof"]["ok"])
        self.assertEqual(job.cancelled,"unfunded-group")
        self.assertIsNone(loop.sweep)

    def test_counterfactual_clock_and_unknown_risk_do_not_force_merges(self):
        from research.flexed_v8.mobile import Costs
        from research.flexed_v8.frontier_batches import propose
        from test_flexed_v8_sweep import history
        h=history(duration=5.5,t=6.7)
        h.update(last_front_overlap=[dict(group=str(i),duration=7.,count=6,overlap_s=2.) for i in range(6)],
                 triple_surveys=[dict(ok=True,sources=[1,2,3],duration=7.) for _ in range(5)])
        def call(opt=OPT,allow=True,method="flexed"):
            return propose(S,Costs(POSES,h),opt,method,allow)
        self.assertEqual(call()["selected"],"combine")
        self.assertEqual(call(allow=False)["selected"],"single")
        self.assertEqual(call(dict(OPT,front_extra_risk=1e-6))["selected"],"single")
        self.assertEqual(call(method="without-history")["proof"]["packets"],
                         [["S1","S2","S3"],["S4","S5","S6"]])
        h["triple_surveys"][1]["duration"]=42.
        h["adjacent_surveys"][0]["duration"]=42.
        self.assertEqual(call()["selected"],"single")
        h["triple_surveys"][1].update(duration=4.,ok=False)
        self.assertEqual(call()["selected"],"single")
