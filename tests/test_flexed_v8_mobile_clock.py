"""Independent public checks for clocks, sealed attempts and joint recourse."""
from pathlib import Path
import unittest

from research.flexed_v8.referee import read
from scripts.flexed_v8_mobile_analysis import check_csv,overlap_at
from scripts.flexed_v8_mobile_mechanism import resource_audit
from scripts.flexed_v8_mobile_resume import terminal_timeout


class Timing(unittest.TestCase):
    def test_deadline_never_bypasses_limit(self):
        failure=dict(type="TransportError",code="timeout",status=None)
        r=dict(error=failure,dispatched_monotonic_seconds=5.,return_monotonic_seconds=50.,
               effective_timeout_seconds=45.)
        self.assertTrue(terminal_timeout(dict(error=failure),[{},r],2,45))
        for fault in ("rate_limit_exceeded","invalid_token","subscription_sharing_usage_limit_exceeded","timeout"):
            self.assertFalse(terminal_timeout(dict(error=failure,external=fault),[r],1,45))
            self.assertFalse(terminal_timeout(dict(error=dict(failure,code=fault,status=429)),[r],1,45))
        self.assertFalse(terminal_timeout(dict(error=failure),[r],2,45))
        self.assertFalse(terminal_timeout(dict(error=failure),[r,{}],2,45))
        self.assertFalse(terminal_timeout(dict(error=failure),[r,r],2,45))

    def test_normalization(self):
        jobs=[(0.,6.,"model",1)]
        acts=[(1.,4.,"move","S2"),(4.,5.,"photo","S2"),(6.,10.,"move","S3")]
        self.assertEqual(overlap_at(jobs,acts,"flexed"),4.)
        self.assertEqual(overlap_at(jobs,acts,"flexed",3.),2.)
        self.assertEqual(overlap_at(jobs,acts,"typefly",3.),2.5)
        self.assertEqual(overlap_at(jobs,acts,"flexed",30.),4.)

    def test_multiple_unknowns(self):
        cfg=read("config/flexed_v8_mobile_02.json")
        result=resource_audit(cfg["policy"],None)
        self.assertEqual(result["count"],180)
        self.assertEqual(result["unsafe"]+result["missed"],0)
        self.assertGreater(result["separate_errors"],0)

    def test_disclosed_clocks(self):
        table=Path("docs/FLEXED_V8_ROW_METRICS.csv")
        if table.exists():
            self.assertTrue(check_csv(table))
