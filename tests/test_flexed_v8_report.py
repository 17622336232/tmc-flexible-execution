"""Public, synthetic checks for the V8 dispatch ledger."""
from unittest import TestCase

from scripts.flexed_v8_report import check_attempts


class MeteredReceipts(TestCase):
    def setUp(self):
        shared=dict(model="gpt-6.1-terra",reasoning_effort="medium",image_sha256=["one"])
        self.sends=[dict(shared,reservation=i,limit=2) for i in (1,2)]
        self.records=[dict(shared,logical_job_attempt=1,dispatched_monotonic_seconds=10.,
                           return_monotonic_seconds=11.,output={"records":[]}),
                      dict(shared,logical_job_attempt=2,dispatched_monotonic_seconds=11.,
                           return_monotonic_seconds=71.,error={"code":"timeout"})]

    def test_timeout_counts_once_and_cannot_be_removed(self):
        self.assertEqual(check_attempts(self.sends,self.records,2),1)
        with self.assertRaises(ValueError):
            check_attempts(self.sends,self.records[:1],2)

    def test_reject_binding_and_model_changes(self):
        for patch in (dict(reasoning_effort="max"),dict(model="alternate"),
                      dict(logical_job_attempt=1),dict(image_sha256=["other"]),
                      dict(dispatched_monotonic_seconds=10.5),dict(output={"ok":True})):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                check_attempts(self.sends,[self.records[0],dict(self.records[1],**patch)],2)

    def test_request_limit_and_empty_attempt(self):
        with self.assertRaises(ValueError):
            check_attempts(self.sends,self.records,1)
        with self.assertRaises(ValueError):
            check_attempts([],[],2)
class FixedServiceFloor(TestCase):
    def test_all_revisions_are_separate(self):
        from pathlib import Path
        import csv
        from scripts.flexed_v8_report import critical_pairs
        with Path("docs/FLEXED_V8_METRICS.csv").open() as stream:
            q=critical_pairs(csv.DictReader(stream))
        self.assertEqual(len(q),9)
        self.assertEqual(q["matched-v8-02"]["srdrone"]["paired"],3)
        self.assertNotIn("original",q["warehouse-v8-04"])
        f=q["matched-v8-06"]["original"]
        self.assertAlmostEqual(f["service_floor_6s"],21.)
        self.assertTrue(f["even_perfect_overlap_insufficient"])
        self.assertAlmostEqual(f["reduction_6s"],.1037,places=4)
        self.assertAlmostEqual(f["ceiling_6s"],.1697,places=4)
        self.assertAlmostEqual(q["matched-v8-07"]["original"]["service_floor_6s"],159.)

    def test_cannot_reprice_timeout_as_a_short_success(self):
        from scripts.flexed_v8_report import critical_pairs
        row=dict(block="case",case="record",method="flexed",status="sealed",strict="False",
                 calls="1",capped_s="300",same_route_6s="6")
        with self.assertRaises(ValueError):
            critical_pairs([row])
        with self.assertRaises(ValueError):
            critical_pairs([dict(row,strict="True",calls="2")])
