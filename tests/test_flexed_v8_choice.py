"""The same ordinary motion cannot confer authority without an explicit choice."""
from unittest import TestCase
from research.flexed_v8.intent import Intention
from research.flexed_v8.choice import permission,offer_prompt,one_pass_repair
from research.flexed_v8.inspection import Inspection
from research.flexed_v8.referee import read
from scripts.flexed_v8_work_choice import assess_reply


SITES=("S1","S2","S3","S4")
ORDER=list(reversed(SITES))
WORK=dict(sweep=ORDER,detail_if="none",finish="H",on_survey="group",on_finish="return_verified")
MOVE=dict(action=dict(type="move",goal="S4"))
SCHEMA=Inspection.load(read("config/flexed_v8_cross_05.json")["transfer"])


class Decision(TestCase):
    def first(self,reply):
        return permission(reply,SITES,"S4",Intention(),{},False,first=True)

    def test_no_route_in_prompt_or_memory_grant(self):
        message="controller\n"+SCHEMA.offer()
        text=offer_prompt(message,SCHEMA,first=True)
        self.assertTrue(text.startswith("controller\n"))
        self.assertTrue(all(v not in text for v in SITES))
        self.assertEqual(offer_prompt(message,SCHEMA,first=False),message)
        for w in (None,dict(WORK,detail_if=None),dict(WORK,sweep=ORDER[:-1]),
                  dict(WORK,sweep=list(SITES)),dict(WORK,on_survey=True),
                  dict(WORK,on_finish=""),dict(WORK,extra=1),dict(WORK,sweep=ORDER+["S3"])):
            self.assertFalse(self.first(dict(MOVE,work=w)).order)
        self.assertFalse(self.first(dict(MOVE,memory=str(WORK))).order)
        self.assertFalse(self.first(dict(work=WORK,action=dict(MOVE["action"],immediate=True))).order)
        self.assertTrue(self.first(dict(MOVE,work=WORK)).on_finish)
        self.assertEqual(self.first(dict(MOVE,work=WORK)).order,tuple(ORDER))

    def test_withdrawals(self):
        prev=self.first(dict(MOVE,work=WORK))
        def after(obj):
            return permission(obj,SITES,None,prev,{"S4":False},False,first=False)
        self.assertEqual(after(dict(records=[])),prev)
        self.assertEqual(after(dict(work=None)),Intention())
        new=after(dict(work=dict(WORK,on_survey="cancel")))
        self.assertFalse(new.on_survey)
        self.assertTrue(new.on_finish)
        cancel=after(dict(work=dict(WORK,on_finish="cancel")))
        self.assertTrue(cancel.on_survey)
        self.assertFalse(cancel.on_finish)

    def test_missing_not_explicit_refusal(self):
        data=dict(scene_conditions=dict(service_poses={k:{} for k in (*SITES,"H")}))
        for answer,status in ((MOVE,"missing"),(dict(MOVE,work=None),"declined"),
                              (dict(MOVE,work=WORK),"valid"),(dict(MOVE,work={}),"invalid")):
            self.assertEqual(assess_reply(data,answer)["outcome"],status)

    def test_repair_uses_same_exposure_and_business_fields(self):
        data=dict(current_image_id="here",recent_images=[dict(image_id="past")],
                  scene_conditions=dict(service_poses={k:{} for k in SITES}))
        recheck=dict(station="S3",field="cracked",image_id="past")
        prompt,amended=one_pass_repair(SCHEMA,recheck,"controller",data)
        self.assertNotIn("裂纹",prompt)
        self.assertNotIn("近拍",prompt)
        self.assertEqual(amended["pending_recheck"],dict(station="S3",field="reading",object_id="S3",image_id="past"))
        self.assertNotIn("pending_recheck",data)
        for invalid in (dict(recheck,station="D3"),dict(recheck,image_id="here"),dict(recheck,image_id="unknown")):
            with self.assertRaises(ValueError):
                one_pass_repair(SCHEMA,invalid,"controller",data)
