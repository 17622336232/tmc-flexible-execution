"""The three motion intervals appear in both arms, never twice."""
from unittest import TestCase
from scripts.flexed_v8_choice_effect import each_time,threshold,summarize


class FixedExposures(TestCase):
    def test_early_motion_can_offset_extra_reads(self):
        legs=[5.,5.,5.]
        self.assertEqual(each_time(legs,[4.]*4),19.)
        self.assertEqual(threshold(legs,[4.]*4),4.)
        self.assertEqual(threshold(legs,[4.]*4,1.),3.)
        self.assertLess(3.,6.)
        self.assertGreater(threshold(legs,[8.]*4,1.),6.)

    def test_keep_the_last_answer_on_the_critical_path(self):
        legs=[5.,5.,5.]
        self.assertEqual(threshold(legs,[2.,3.,4.,9.]),9.)
        self.assertEqual(threshold(legs,[9.,2.,3.,4.]),8.)
        for times in ([2.,3.,4.],[2.,3.,4.,float("nan")],[2.,3.,4.,0.]):
            with self.assertRaises(ValueError):
                each_time(legs,times)
        with self.assertRaises(ValueError):
            threshold(legs,[1.]*4,-1.)

    def test_missing_comparisons_are_not_zero_differences(self):
        row=dict(group="a",reason="comparison-arm-failure")
        x=summarize([row])
        self.assertEqual(x["matched"],0)
        self.assertFalse(x["mean_phases"])
        with self.assertRaises(ValueError):
            summarize([row,row])
