"""The same unresolved suffix makes no positive saving in either direction."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from research.flexed_v8.panel_timing import transport_window,conditional_credit
import test_flexed_v8_choice_meter as meter
from test_flexed_v8_phase_timing import example


class Credit(TestCase):
    def test_inverse_width_keeps_all_unresolved_tail_risk(self):
        for need in (1,2):
            s=meter.InverseWidth()
            s.setUp()
            s.plan=replace(s.plan,combine_follow=(need==2))
            for row in s.rows:
                for tag in ("each","together"):
                    row[tag][0].update(values=[False]*need+[True]*(4-need))
            q=s.quote(support_groups=True)
            self.assertFalse(q["changed"])
            self.assertEqual(q["shared_tail_risk"][need],1.)
            self.assertLessEqual(q["scores"]["each"]["gain_s"],0.)

    def test_adverse_time_is_not_laundered_by_a_shared_failure(self):
        for loss in (0.,.3,1.):
            self.assertEqual(conditional_credit(-2.,loss),-2.)
            self.assertAlmostEqual(conditional_credit(2.,loss),2.-2.*loss)
        with self.assertRaises(ValueError):
            conditional_credit(3.,1.02)

    def setUp(self):
        self.plan=SimpleNamespace(gated=False,filters=(("blocked",False),),collective=False)
        self.rows=[example(i) for i in range(4)]
        self.cost={0:(0.,0.),1:(0.,.5),2:(0.,1.)}
        for r in self.rows:
            r["each"][0]["duration"]=[5.]*4
            r["together"][0]["duration"]=[5.]

    def read(self,active=True):
        return transport_window(self.rows,"blocked",self.plan,None,(3.,3.,3.),self.cost,
                            dict(min_rows=4,service_bound=45,count_matched_tail=active))

    def test_a_missing_two_detail_timing_is_not_a_zero_release_failure(self):
        previous,_=self.read(False)
        self.assertEqual([q.outcome[0] for q in previous],[0.]*4)
        sample,details=self.read()
        self.assertEqual(sample[0].outcome[0],6.)
        self.assertEqual(details["cross_count_stress_s"],0.)
        self.assertEqual(list(details["common_release"]),[0])

    def test_do_not_claim_more_support_for_duplicates(self):
        for tag in ("each","together"):
            self.rows[-1][tag][0]["values"][1]=False
            self.rows[-1][tag].append(deepcopy(self.rows[-1][tag][0]))
        sample,details=self.read()
        self.assertEqual(sample[0].outcome[0],5.25)
        self.assertEqual(details["common_release"][1]["each_mass"],.25)
        self.rows[0]["each"][0]["status"]="timeout"
        sample,details=self.read()
        self.assertAlmostEqual(details["timeout_mass"],.25)
        self.assertEqual(sample[0].outcome[0],3.75)

    def test_unmatched_strata_do_not_get_crossed(self):
        self.rows[0]["each"][0]["values"]=[True,False,True,True]
        self.rows[1]["together"][0]["values"]=[False,False,True,True]
        samples,why=self.read()
        self.assertFalse(samples)
        self.assertEqual(why["reject"],"unmatched-release-count")
        old,_=self.read(False)
        guarded,info=transport_window(self.rows,"blocked",self.plan,None,(3.,3.,3.),self.cost,
                           dict(min_rows=4,service_bound=45,count_matched_tail=True,worst_tail_fallback=True))
        self.assertEqual(info["wide_fallback"],"unmatched-release-count")
        self.assertEqual(guarded,old)
        self.rows[0]["together"][0]["status"]="timeout"
        self.assertFalse(transport_window(self.rows,"blocked",self.plan,None,(3.,3.,3.),self.cost,
                           dict(min_rows=4,service_bound=45,count_matched_tail=True,worst_tail_fallback=True))[0])
