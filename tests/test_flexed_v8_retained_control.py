"""Public fixture for the *actual controller*, using no archived pictures."""
from unittest import TestCase
from unittest.mock import patch

from scripts import flexed_v8_retained_control as module
from scripts.flexed_v8_retained_control import one
from scripts.flexed_v8_component_clocks import design,routes
from test_flexed_v8_scalar_loop import history


def cell(mask=(1,1,1,1),arm='order',clock=14.,notes=None,**kw):
    motion=[dict(scene='equipment',source="H",target="H",kind="photo",
                 median_s=.28,high_s=.36,layouts=5,indirect=0)]
    work=dict(coverage="all",detail_if=dict(field="cracked",op="eq",value=True),finish="H",**kw)
    fake=dict(action={"type":"move","goal":"S1"},records=[],work=work)
    with patch('scripts.flexed_v8_material_protocol.mission_costs',lambda cfg,h:h), \
            patch('scripts.flexed_v8_field_protocol.calibrate',lambda cfg,h,m:dict(h,identity_bank={})), \
            patch.object(module,'entry',return_value=fake),patch.object(module,'prior',return_value=history()):
        return one(85,tuple(map(bool,mask)),((clock,1.),)*4,arm,{},motion,constructed=True,inspect=notes)


class Retained(TestCase):
    def test_receipt_releases_the_last_picture_only_after_a_positive(self):
        yes=cell()
        no=cell((1,1,1,0))
        self.assertEqual(yes["prefix"],no["prefix"])
        self.assertEqual([k for k,a in yes["prefix"]],["D4","D3"])
        self.assertEqual((yes["remote"],yes["included"],yes["calls"],yes["shots"]),(1,4,6,9))
        self.assertEqual((no["remote"],no["discarded"],no["calls"],no["shots"]),(0,1,6,9))
        self.assertEqual(yes["evidence"],"S1 S2 S3 S4 D1 D2 D3 D4")
        self.assertEqual(no["evidence"],"S1 S2 S3 S4 D1 D2 D3")
        self.assertEqual(yes["evidence"],cell(arm="old")["evidence"])

    def test_explicit_second_order_rejects_early_physical_reversal(self):
        v=cell(after_survey=["D1","D2","D3","D4"])
        self.assertEqual([k for k,a in v["prefix"]],["D1"])
        self.assertFalse(v["remote"])
        self.assertEqual(v["evidence"],"S1 S2 S3 S4 D1 D2 D3 D4")

    def test_same_service_arrival_prevents_any_second_leg(self):
        yes=cell(clock=1.5)
        no=cell(mask=(1,1,1,0),clock=1.5)
        self.assertEqual(yes["prefix"],no["prefix"])
        self.assertFalse(yes["chain"] or yes["remote"] or no["remote"])

    def test_never_issues_an_unreleased_or_duplicate_group(self):
        for a in ("old","retain","order","without-P","without-G"):
            for m in ((0,0,0,0),(0,0,1,1),(1,1,0,1)):
                v=cell(m,arm=a)
                self.assertEqual(len(set(v["evidence"].split())),4+sum(m))
                if not m[3] or a in ("old","without-P","without-G"):
                    self.assertFalse(v["remote"])

    def partial(self,damage):
        make=module.instrument
        test=self
        def broken(schedule):
            class Reader(make(schedule)):
                def request(self,prompt,data,images):
                    qq=data.get('question_photos',[])
                    if not qq:
                        raise ValueError("Handback")
                    z=super().request(prompt,data,images)
                    if len(qq)>1:
                        test.assertNotIn("current_image_id",data)
                        test.assertEqual([q["view"] for q in qq],["D1","D2","D4"])
                        k=qq[-1]['view']
                        self.missing=z["records"].pop()
                        self.accepted.pop(k)
                        self.asked.pop()
                        if damage=='duplicate':
                            z["records"].append(z["records"][0])
                    elif any(q["view"].startswith("D") for q in qq):
                        test.assertEqual(z["records"],[self.missing])
                        test.assertEqual(qq[0]["view"],"D4")
                        if damage=='again':
                            return {"records":[]}
                    return z
            return Reader
        def trace(events,cam):
            return dict(events=[v["event"] for v in events
                            if v["event"] in ("clarify-existing","consumed-material")])
        with patch.object(module,"instrument",broken),patch.object(module,"verify",trace):
            return cell((1,1,0,1))

    def test_one_repair_on_identical_exposure_then_receipt(self):
        done=self.partial("repair")
        self.assertEqual(done["events"],["clarify-existing","consumed-material"])
        self.assertEqual((done["calls"],done["shots"]),(7,8))
        with self.assertRaisesRegex(ValueError,"Handback"):
            self.partial("again")
        with self.assertRaisesRegex(ValueError,"Handback|Unsupported synchronous"):
            self.partial("duplicate")

    def test_authority_must_survive_collection(self):
        from research.flexed_v8.material_execution import MaterialWork
        from dataclasses import replace
        question=MaterialWork.question
        verified=[]
        def revoked(controller,data,images):
            if controller.attached_group:
                robot=controller.robot
                task=controller.bound_task
                self.assertIsNone(question(controller,dict(data,authorized_task=task+" changed"),images))
                self.assertIsNone(question(controller,data,[dict(p,data=b"other") for p in images]))
                original=robot.timing_scope
                robot.timing_scope=replace(original,independent_follow=False)
                self.assertIsNone(question(controller,data,images))
                robot.timing_scope=original
                verified.append(True)
            return question(controller,data,images)
        with patch.object(MaterialWork,"question",revoked):
            self.assertEqual(cell()["included"],4)
        self.assertEqual(verified,[True])


class Calibration(TestCase):
    def test_signed_support_requires_the_exact_width_and_camera(self):
        from types import SimpleNamespace as NS
        from research.flexed_v8.conditional_choice import unsupported_follow
        from research.flexed_v8.scalar_read import shape
        from scripts.flexed_v8_field_protocol import controls,study
        sensor=controls(study(83))["inspection"]
        plan=NS(gated=True,combine_follow=True,follow=("D1","D2","D3","D4"))
        opts=dict(support_groups=True,scalar_camera=True,typed_camera=True,min_rows=4,service_bound=48)
        sig=shape(sensor,sensor.second)
        reads=[dict(n=2,block=str(i),field=sensor.second,shape=sig,duration=6.,write_s=1.,
                    status="complete") for i in range(4)]
        pairs=[dict(block=str(i),shape=sig,agree=True,each=[{},{}]) for i in range(4)]
        costs=NS(prior=dict(two_views=reads,camera_shapes={sensor.second:sig},detail_pairs=pairs))
        def missing(n=2):
            return unsupported_follow(plan,[(plan.follow[:n],)],sensor,costs,opts)
        self.assertFalse(missing())
        self.assertEqual(missing(3),(3,))
        opts["scalar_camera"]=False
        self.assertEqual(missing(),(2,))
        opts["scalar_camera"]=True
        pairs[0]["agree"]=False
        self.assertEqual(missing(),(2,))
        pairs[0]["agree"]=True
        reads[-1].update(status="unresolved")
        self.assertEqual(missing(),(2,))

    def test_balanced_per_layout_no_model(self):
        from itertools import permutations
        for i in range(4):
            grid=routes(i)
            pairs=[(a,b) for row in grid for a,b in zip(row[4:7],row[5:8])]
            self.assertCountEqual(pairs,permutations(("D1","D2","D3","D4"),2))
            self.assertEqual(len({row[4] for row in grid}),4)
            self.assertEqual(len({row[-2] for row in grid}),4)
        plan=design()
        self.assertEqual(plan["calls"],0)
        self.assertEqual(len({v["settings"]["seed"] for v in plan["cases"].values()}),12)
