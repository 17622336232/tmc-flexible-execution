from unittest import TestCase
from scripts.flexed_v8_front_wait import components,gain,prefix,summarize


class FrontWait(TestCase):
    def test_blocking_uses_physical_intersection(self):
        roles=["entry","S3","S3","D1","D2"]
        costs=[dict(role=k,speed=1.,time=6.,intervals=spans)
               for k,spans in zip(roles,[[],[(0.,7.)],[(0.,1.)],[(0.,5.)],[]])]
        item=dict(passed=True,costs=costs,observed_wait=18.)
        self.assertEqual(components(item),dict(entry=6.,front_1=0.,front_2=5.,
                         other_reads=1.,last_read=6.))
        self.assertIsNone(components({"passed":False}))
        with self.assertRaises(ValueError):
            components(dict(item,observed_wait=19.))
        costs[-1]["role"]="home"
        with self.assertRaises(ValueError):
            components(item)

    def test_late_leg_and_no_matching_leg(self):
        self.assertEqual(gain(6.,3.,3.,4.,.1),-1.)
        self.assertAlmostEqual(gain(1.,3.,3.,4.,.1),-3.1)
        self.assertIsNone(gain(6.,3.,3.,None,.1))
        for t in [-1.,float("nan")]:
            with self.assertRaises(ValueError):
                gain(t,3.,3.,4.,.1)
        with self.assertRaises(ValueError):
            gain(6.,3.,3.,0.,.1)

    def test_closed_outcome_does_not_cross_prefix_boundary(self):
        for key in ("output","return_monotonic_seconds","error","wall_seconds"):
            q=dict(input={},image_sha256=[],dispatched_monotonic_seconds=1.)
            q[key]=None
            with self.assertRaisesRegex(ValueError,"boundary"):
                prefix(None,None,[{},{}],q,[],[],[])

    def test_no_future_selection_or_credit_on_denied_route(self):
        a=dict(passed=True,actual="D5",suggested="D1",total_s=70.,parts={"front_2":6.},
            prefix=dict(real_deferral=[],resources={"S4":{"covered":False},"S5":{"covered":True}}),
            flight_to_first=5.,estimates={"S4":dict(resource_room=False,fast=8.,supported=True),
                                          "S5":dict(resource_room=True,fast=-1.,supported=True)})
        v=summarize([a,dict(passed=False)])
        self.assertEqual((v["count"],v["delivered"],v["changed_goal"]),(2,1,1))
        self.assertEqual(v["hindsight_max_mean_s"],0.)
        a["estimates"]["S5"].update(supported=False,fast=None)
        self.assertEqual(summarize([a])["hindsight_max_mean_s"],5.)
