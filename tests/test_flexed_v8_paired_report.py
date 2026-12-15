"""Accounting from the public tables alone."""
from unittest import TestCase
from scripts.flexed_v8_paired_report import PUBLIC,verify,literal_plan
from scripts.flexed_v8_mobile_analysis import check_csv
from scripts.flexed_v8_execution_roles import public,summary


class EvidenceAndOutcomes(TestCase):
    def test_unchanged_positions(self):
        data=check_csv(PUBLIC)
        r=verify(data)
        self.assertEqual(len(data),12)
        self.assertEqual(sum(int(e["dispatched"]) for e in data),85)
        self.assertEqual(r["shared"],["row-cross32"])
        self.assertEqual(r["arms"]["original"]["pass_count"],1)
        self.assertEqual(r["plans"],{"not_compared":3})
        for key,value in (("early","1"),("required","7"),("entry_wait_s","0.0"),("role","error")):
            altered=[dict(v) for v in data]
            if key=="role":
                altered.pop(0)
            else:
                altered[-1][key]=value
            with self.assertRaises(ValueError):
                verify(altered)

    def test_attribution(self):
        rows=public()
        self.assertEqual(len(rows),60)
        self.assertEqual(sum(int(e["dispatched"]) for e in rows),327)
        r=summary(rows)
        for g in r.values():
            self.assertEqual(g["all"]["arms"]["srdrone"]["recorded_reflections"],0)
        first=r["development-1"]["all"]["contrasts"]["typefly"]
        self.assertAlmostEqual(first["serial_reference_s"],52.88,places=2)
        self.assertLess(first["serial_reference_s"],first["flexed_s"])
        counts=[g["all"]["arms"]["flexed"] for g in list(r.values())[:2]]
        self.assertEqual(sum(v["later_turns"] for v in counts),40)
        self.assertEqual(sum(v["control_with_evidence"] for v in counts),31)

    def test_program_roles(self):
        for method,document in (("srdrone",{"xml":"<Sequence><Visit name='D1'/><Probe name='D1|D2'/></Sequence>"}),
                                 ("typefly",{"program":"v('D1');v('D2');p('D1|D2');"})):
            r=literal_plan(document,method)
            self.assertEqual(r["planned_start"],"D1")
            self.assertEqual(r["planned_batch"],2)
