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

class ReadWindow(TestCase):
    def test_terminal_read_is_not_free_motion(self):
        from scripts.flexed_v8_choice_replay import matched_window
        x=matched_window([6.]*4,[4.]*3,[.3]*3,8.,.04)
        self.assertEqual(x["single_ideal_s"],24.)
        self.assertAlmostEqual(x["group_proxy_spares_s"],20.94)
        self.assertAlmostEqual(x["group_dead_heat_s"],11.06)
        y=matched_window([2.,2.,2.,7.],[4.]*3,[.3]*3,8.,.04)
        self.assertEqual(y["single_ideal_s"],19.)
        self.assertLess(y["difference_with_proxy_s"],0)
        with self.assertRaises(ValueError):
            matched_window([2.]*3,[4.]*3,[.3]*3,8.,.04)

    def test_clock_budget_requires_a_fixed_serial_trace(self):
        from scripts.flexed_v8_cross import sequential_budget
        jobs=[(i*10,i*10+6,"model",i+1) for i in range(6)]
        body=[(-1,-.5,"photo","H")]
        reads=[dict(accepted=[],role="move")]
        for i,k in enumerate(SITES):
            t=i*10+6
            body.extend([(t,t+3,"move",k),(t+3,t+4,"photo",k)])
            reads.append(dict(accepted=[k],role="move"))
        body.extend([(46,49,"move","H"),(49,50,"photo","H")])
        reads.append(dict(accepted=[],role="submit"))
        r=dict(passed=True,early=0,deferred=0,overlap_s=0.,dispatched=6,jobs=reads,elapsed_s=57.)
        self.assertAlmostEqual(sequential_budget(r,jobs,body)["overlap_ceiling_s"],12.)
        self.assertIsNone(sequential_budget(dict(r,passed=False),jobs,body))
        self.assertIsNone(sequential_budget(dict(r,early=1),jobs,body))
        self.assertIsNone(sequential_budget(r,jobs,body[:-1]))

    def test_view_represents_negative_findings_and_escapes_text(self):
        from scripts.flexed_v8_cross_view import title
        packet=dict(asset_id="<x>",vehicle_present=True,color="red",restricted=False,selected=True)
        detail=title(dict(facts=dict(reading=packet)))
        self.assertNotIn("<x>",detail)
        self.assertIn("白线",detail)
        self.assertIn("红色",detail)
        self.assertIn("未入选",title(dict(facts=dict(reading=dict(packet,selected=False)))))
