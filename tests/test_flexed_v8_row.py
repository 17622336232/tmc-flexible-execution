from copy import deepcopy
import unittest
from research.flexed_v8.row import candidate

class LocalRow(unittest.TestCase):
    def setUp(self):
        self.instruction="检查这一排设备外壳是否有裂纹，只有肯定后才准查设备编号。"
        self.src=dict(verified=True,digest="sig",frame="photo",available=1.)
        self.question="设备外壳是否有裂纹？"
        self.prior=dict(input=dict(authorized_task=self.instruction),dispatched_monotonic_seconds=1.,
            return_monotonic_seconds=2.,output=dict(program=dict(scope=dict(mode="all"),fields={"cracked":"flag"}),
             conditional=dict(status="supported",object_scope="row",question=self.question)))
        self.obs=dict(input=dict(onboard_image_id="photo",object_scope="row",question=self.question),
            dispatched_monotonic_seconds=2.1,return_monotonic_seconds=3.,image_sha256=["sig"],
            output=dict(targets=[dict(description=k,bbox=b,view_sufficient=y) for k,b,y in (
                ("A",[0,.2,.2,.8],True),("B",[.3,.2,.6,.8],True),("C",[.7,.2,1.,.8],False))]))

    def offer(self):
        return candidate(self.instruction,self.prior,self.obs,self.src)

    def test_only_matching_regions(self):
        s=self.offer()
        self.assertTrue(s.actionable())
        self.assertEqual((s.total_proposed,s.rejected),(3,1))
        self.assertEqual([x.description for x in s.regions],["A","B"])
        test=dict(question=self.question,frame_id="photo",bbox_in_attached_photo=[.3,.2,.6,.8],target_description="B")
        self.assertEqual(s.matches(3.,test,["sig"]),1)
        self.assertIsNone(s.matches(2.99,test,["sig"]))
        self.assertIsNone(s.matches(4.,test,["stale"]))
        self.assertIsNone(s.matches(4.,dict(test,target_description="A"),["sig"]))
        self.assertIsNone(s.matches(4.,dict(test,question="设备本体编号？"),["sig"]))

    def test_unknown_scope_remains_unknown(self):
        for f in ("verified","frame","digest"):
            bad={**self.src,f:None}
            self.assertFalse(candidate(self.instruction,self.prior,self.obs,bad).actionable())
        self.obs["output"]["targets"].append(deepcopy(self.obs["output"]["targets"][0]))
        self.assertFalse(self.offer().actionable())

    def test_single_and_unavailable_scopes(self):
        self.prior["output"]["program"]["scope"]["mode"]="target"
        self.assertFalse(self.offer().actionable())
        self.prior["output"]["program"]["scope"]["mode"]="all"
        self.prior["return_monotonic_seconds"]=3
        self.assertFalse(self.offer().actionable())
        self.prior["return_monotonic_seconds"]=2
        self.obs["error"]={"code":"timeout"}
        self.assertFalse(self.offer().actionable())

    def test_property_question_not_identity(self):
        for key in ("编号","温度","身份"):
            question="设备有裂纹时，"+key+"是什么？"
            self.obs["input"]["question"]=self.prior["output"]["conditional"]["question"]=question
            self.assertFalse(self.offer().actionable())
