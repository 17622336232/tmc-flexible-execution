"""No lookahead or imputation of measurements in the local clock."""
from math import inf,nan
from unittest import TestCase
from test_flexed_v8_prefix_history import row,study,controls
from research.flexed_v8.recent_pace import pace,changed,quantile,post_series


class Calibrate(TestCase):
    def setUp(self):
        self.data=[row(i,t=5.) for i in range(4)]
        self.camera=controls(study(85))["inspection"]
        self.pool=post_series(self.data,self.camera)

    def test_keeps_an_earlier_observation_after_late_controller(self):
        case=self.data[0]["each"][0]
        case["observations"][3]["scope"]="controller"
        self.data[1]["each"]*=3
        hist=post_series(self.data,self.camera)
        self.assertEqual(len(hist),23)
        self.assertAlmostEqual(sum(r.weight for r in hist),4.)
        self.assertEqual(quantile(hist,.5),4.)
        mismatch=controls(study(82))["inspection"]
        self.assertEqual(post_series(self.data,mismatch),[])

    def test_a_failed_connection_cannot_be_a_successful_short_clock(self):
        item=self.data[0]["each"][0]
        item["write_s"][0]=None
        self.assertFalse(post_series(self.data,self.camera))
        item["observations"][0].update(status="failed",outcome=[])
        self.assertEqual(len(post_series(self.data,self.camera)),15)
        item["write_s"][0]=2.
        item["observations"][0]["status"]="timeout"
        events=post_series(self.data,self.camera)
        self.assertEqual((events[0].duration,events[0].status),(3.,"censored"))
        self.assertEqual(changed(events,.8,44.)[0],events[0])

    def test_censor_a_changed_or_unchanged_excess_and_keep_its_block(self):
        for scale,limit in ((1.,4.),(2.,7.)):
            late=changed(self.pool,scale,limit)[0]
            self.assertEqual((late.status,late.duration,late.outcome,late.context),
                             ("censored",limit,(),()))
            self.assertEqual((late.block,late.weight),("0",.25))
        self.assertEqual(self.pool[0].duration,4.)
        self.assertEqual(self.pool[0].status,"complete")

    def test_shrinkage_has_exactly_one_neutral_observation(self):
        self.assertAlmostEqual(pace(self.pool,[16.],4),2.)
        self.assertAlmostEqual(pace(self.pool,[8.,2.],4),1.)
        for past in ([],[0.],[inf],[nan],[True],[-2.]):
            self.assertEqual(pace(self.pool,past,4),1.)
        self.assertEqual(pace(self.pool,[16.],5),1.)
        for invalid in (0.,nan,-1.,inf):
            self.assertRaises(ValueError,changed,self.pool,1.,invalid)
            self.assertRaises(ValueError,changed,self.pool,invalid,45.)
