"""A shared answer cannot grant the acquisition of either of its own photos."""
from copy import deepcopy
import unittest

from research.flexed_v8.survey_pair import bundle


class PairContract(unittest.TestCase):
    def setUp(self):
        origin=dict(x=-5.,y=-4.,z=1.2,yaw=.7)
        poses={"S1":dict(x=-2.,y=-.4,z=1.2,yaw=1.57),"S2":dict(x=0.,y=-.4,z=1.2,yaw=1.57),
               "D1":dict(x=-2.,y=.5,z=1.05,yaw=1.57),"H":origin}
        self.sites=["S1","S2"]
        def measurement(k):
            return dict(position={n:poses[k][n] for n in "xyz"},yaw=poses[k]["yaw"],station=k)
        def photo(k,t):
            return dict(measurement(k),image_id="pic"+k,key=k,epoch="static",
                        ros_stamp=t,after=t-.2,sha256="valid",camera_begin=t-1.,received=t+.01)
        self.data=dict(current_image_id="picS1",geometry=measurement("S1"),
                       scene_conditions=dict(service_poses=poses,state_version="static",dynamic=False),
                       view_history=[],records=[],execution_clock=dict(elapsed_seconds=2.,remaining_seconds=10.))
        self.opts=dict(data=self.data,first=photo("S1",3),second=photo("S2",6),
                       geometry=measurement("S2"),order=self.sites,remaining=list(self.sites),
                       elapsed=3.,anchor=photo("H",1))

    def test_two_real_surveys_no_answermaking(self):
        before=deepcopy(self.opts)
        got=bundle(**self.opts)
        self.assertEqual(before,self.opts)
        self.assertEqual(got["execution_clock"]["remaining_seconds"],7)
        self.assertEqual(got["records"],[])
        self.assertEqual([v["field"] for v in got["pending_surveys"]],["cracked","cracked"])
        self.assertEqual([v["image_id"] for v in got["recent_images"]],["picH","picS1"])
        self.assertEqual(got["current_image_id"],"picS2")

    def test_no_partial_plan_reused_result_wrong_epoch_or_closeup(self):
        for change in (dict(order=["S1"]),dict(order=["S2","S1"]),dict(remaining=["S2"]),
                       dict(data=dict(self.data,records=[dict(object_id="S2")])),dict(elapsed=10.),
                       dict(data=dict(self.data,scene_conditions=dict(self.data["scene_conditions"],dynamic=True)))):
            with self.assertRaises(ValueError):
                bundle(**dict(self.opts,**change))
        for delta in (dict(epoch="fresh"),dict(ros_stamp=.1),dict(sha256=""),dict(key="D1"),
                      dict(image_id="picS1"),dict(camera_begin=.5),dict(yaw=0)):
            with self.assertRaises(ValueError):
                bundle(**dict(self.opts,second=dict(self.opts["second"],**delta)))
