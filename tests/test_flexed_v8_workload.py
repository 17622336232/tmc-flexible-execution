"""The pressure workload changes the simulated world, never the planner input."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from research.flexed_v8.referee import read
from scripts.flexed_v8_row import fixture,public_controls

BASE=read("config/flexed_v8_mobile_12.json")
PRESSURE=read("config/flexed_v8_pressure_01.json")


class Workload(unittest.TestCase):
    def test_private_assignment_does_not_enter_policy(self):
        self.assertIsNone(fixture(BASE))
        self.assertEqual(fixture(PRESSURE),6)
        self.assertEqual(BASE["instruction"],PRESSURE["instruction"])
        self.assertEqual(public_controls(PRESSURE),
                         public_controls(dict(PRESSURE,id="row-pressure02",seed=5,calibration_cracks=0)))
        self.assertEqual(set(public_controls(PRESSURE)),{"policy","motion_budget"})
        for corrupt in (dict(BASE,calibration_cracks=4),dict(PRESSURE,study="heldout"),
                        dict(PRESSURE,count=3),dict(PRESSURE,calibration_cracks=True),
                        dict(PRESSURE,calibration_cracks=8),dict(PRESSURE,id="row-dev13")):
            with self.assertRaises(ValueError):
                fixture(corrupt)

    def test_generator_leaves_default_condition_and_other_attributes_intact(self):
        try:
            from experiments.task_attack_integrity.scene import build_scene
        except ModuleNotFoundError as error:
            self.skipTest("Host renderer unavailable: "+str(error.name))
        with TemporaryDirectory() as d:
            results=[]
            for i,count in enumerate((None,0,4,6)):
                ch=build_scene(Path(d)/str(i),829562,"cracks",6,development_cracks=count)
                devices=ch["truth"]["devices"]
                self.assertEqual(sum(v["cracked"] for v in devices),2 if count is None else count)
                results.append([{k:v for k,v in item.items() if k!="cracked"} for item in devices])
            self.assertTrue(all(row==results[0] for row in results))
