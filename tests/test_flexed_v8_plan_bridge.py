from csv import DictReader
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from xml.etree.ElementTree import Element,SubElement,tostring
from research.flexed_v8.inspection import Inspection
from scripts.flexed_v8_plan_bridge import batch_contract,convert
from scripts.flexed_v8_independent_work import authority,validate
from scripts.flexed_v8_reverse_control import tree_order


def plan():
    p=Element("Sequence")
    for i in "1234":
        SubElement(p,"Visit",name="S"+i)
    SubElement(p,"Probe",name="S1|S2|S3|S4")
    for i in "1234":
        gate=SubElement(p,"Fallback")
        SubElement(SubElement(gate,"Inverter"),"Visible",name="S"+i)
        SubElement(gate,"Inspect",name="D"+i)
    SubElement(p,"Goto",name="H")
    SubElement(p,"Submit")
    return p


class WholeProgram(TestCase):
    def setUp(self):
        self.camera=Inspection("box_count","lt",3,"asset_id","front","detail")
        self.scope=NS(camera=self.camera,independent_follow=True,parallel=True,
                       defer=True,combine=True,instruction_hash=sha256(b"t").hexdigest())

    def test_preserve_measurement_and_permission(self):
        tree=plan()
        original=tostring(tree)
        r=convert(tree,"t",self.scope)
        self.assertEqual(r["records"],[])
        self.assertEqual(r["work"]["detail_if"],{"field":"box_count","op":"lt","value":3})
        self.assertEqual(r["work"]["after_survey"],["D1","D2","D3","D4"])
        self.assertEqual(convert(tree_order(tree),"t",self.scope)["work"]["after_survey"],
                         ["D4","D3","D2","D1"])
        self.assertEqual(original,tostring(tree))
        self.assertIsNone(convert(tree,"new",self.scope))
        self.scope.combine=False
        self.assertIsNone(convert(tree,"t",self.scope))

    def test_unknown_or_dependent_programs_are_left_alone(self):
        for part in (0,4,5,-1):
            t=plan()
            t[part].set("unknown","extra")
            self.assertIsNone(batch_contract(t))
        for replace in (lambda p:p[5][0][0].set("name","S3"),
                        lambda p:p[7][1].set("name","D2"),
                        lambda p:p[2].set("name","S1"),
                        lambda p:p.append(Element("Submit")),
                        lambda p:p.remove(p[3])):
            t=plan()
            replace(t)
            self.assertIsNone(batch_contract(t))

    def test_extra_permission_is_required(self):
        flags=dict(scalar_camera=True,typed_camera=True,typed_guards=True,
                 relation_binding=True,schedule_released=True,retain_explicit=True)
        self.assertTrue(authority(self.scope,flags,self.camera))
        for name in flags:
            self.assertFalse(authority(self.scope,dict(flags,**{name:False}),self.camera))
        self.scope.independent_follow=False
        self.assertFalse(authority(self.scope,flags,self.camera))

    def test_reorder_cannot_lose_or_merge_a_duty(self):
        x=dict(complete=True,reviewed=True,observed=[["S1","S2"],["D1"],["D2"]],
               legs=["S1","S2","S3","S4","H"],calls=4)
        self.assertEqual(validate(x,dict(x,observed=[["S1","S2"],["D2"],["D1"]])),"reordered")
        with self.assertRaises(ValueError):
            validate(x,dict(x,observed=[["S1","S2"],["D1","D2"]]))

    def test_public_intact_programs(self):
        with Path("docs/FLEXED_V8_SAME_PLAN_CHECKS.csv").open() as f:
            rows=[x for x in DictReader(f) if x["arm"]=="bound"]
        self.assertTrue(all(x["match"]=="equal" for x in rows))
        self.assertEqual(sum(int(x["cells"]) for x in rows),650)
        self.assertEqual(sum(int(x["cells"]) for x in rows if x["supported"]=="True"),490)
        with Path("docs/FLEXED_V8_MATCHED_ASYNC_SAME.csv").open() as f:
            controls=list(DictReader(f))
        self.assertEqual(sum(int(x["cases"]) for x in controls),230)
