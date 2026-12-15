"""An old camera clock may omit the write, never its measured peer's residual."""
from itertools import product
from types import SimpleNamespace
from unittest import TestCase

from research.flexed_v8.receipt_swap import overlap_interval
from research.flexed_v8.paired_choice import Plan


def shot(block,total,setup,status="complete"):
    return dict(n=1,field="blocked",duration=total,write_s=setup,
                outcome=[True] if status=="complete" else [],status=status,block=str(block))


def estimate(observed,source=1.,missing=5.,leg=4.,status="complete",transfer=True):
    cells=[r for i in range(4) for r in (shot(i,6.,observed),shot(i,missing,None,status))]
    prior=dict(two_views=cells,one_image_transport=[shot(i+5,5.,source) for i in range(4)])
    opt=dict(min_rows=4,resamples=8,transfer_setup=transfer,require_write=True)
    cal=SimpleNamespace(plan=Plan(("S1",),("D1",),False,False,True,True,True,False,(),"x"),
                        schema=None,costs=SimpleNamespace(prior=prior),options=opt)
    return overlap_interval(cal,("S1",),leg)


class InstrumentedSubset(TestCase):
    def test_seen_upload_cannot_be_replaced_with_faster_setup(self):
        q=estimate(5.)
        self.assertEqual(q["low"],.5)
        self.assertEqual(q["high"],2.5)
        self.assertIsNone(q["transfer"])

    def test_no_implicit_positive_credit_on_timed_out_reads(self):
        q=estimate(1.,status="timeout")
        self.assertEqual(q["low"],2.)
        self.assertEqual(q["loss"],.5)

    def test_measured_credits_and_mixed_bootstrap_bounds(self):
        for delay,u,total,leg in product((.2,1.,3.5,5.8),(0.,1.,4.),(.5,2.5,7.),(.2,2.,4.,9.)):
            with self.subTest(upload=delay,source=u,duration=total,action=leg):
                q=estimate(delay,u,total,leg)
                raw=estimate(delay,u,total,leg,transfer=False)
                self.assertTrue(0<=raw["low"]<=q["low"]<=q["high"]<=leg+1e-10)
                self.assertEqual(q["high"],raw["high"])
                if delay>u:
                    self.assertEqual(q["low"],raw["low"])
