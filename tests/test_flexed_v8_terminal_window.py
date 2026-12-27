from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from research.flexed_v8.detail_timing import window
from research.flexed_v8.paired_support import diagnostics,supported
from scripts.flexed_v8_waypoint_trial import Unobserved
from test_flexed_v8_paired import P
from test_flexed_v8_scalar_loop import pairs,fixture
from test_flexed_v8_split_survey import fakes


class ObservedPairs(TestCase):
    def test_reject_the_whole_profile_for_one_unusable_block(self):
        sig=pairs()[0]["shape"]
        def ids(x):
            return supported(dict(series=[],detail=x),4)
        self.assertEqual(ids(pairs()),(sig,))
        for attr in (dict(write_s=None),dict(write_s=0.,duration=float("inf")),
                     dict(status="failed"),dict(write_s=5.,duration=5.)):
            rows=pairs()
            rows[0]["each"][0].update(attr)
            self.assertFalse(ids(rows))
        self.assertFalse(ids(pairs()+pairs()[:1]))
        self.assertFalse(ids(pairs()+[dict(pairs()[0],block="fifth",agree=False)]))

    def test_missing_versus_mismatched_are_both_ineligible(self):
        bank=fakes(fixture(75)[0])["scalar_bank"]
        self.assertEqual(len(supported(bank,4)),1)
        bank["series"][0]["each"][0]["status"]="failed"
        bank["series"][1]["disagreement"]=True
        row,=diagnostics(bank,4)
        self.assertEqual((row["complete"],row["missing"],row["conflict"]),(2,1,1))
        self.assertFalse(row["eligible"])

    def test_no_primary_support_from_unbound_events(self):
        bank=fakes(fixture(75)[0])["scalar_bank"]
        bank["series"][0]["together"][0]["observations"][0]["scope"]="other"
        self.assertFalse(supported(bank,4))
        with self.assertRaises(ValueError):
            supported(bank,0)


class MapWindow(TestCase):
    def setUp(self):
        self.query=Mock(side_effect=Unobserved("known observation needed"))
        self.platform=NS(fixed_until_movement=True,check_goal=self.query)
        self.r=NS(flight=NS(platform=self.platform,goals=dict(D3=object())),
                  active=lambda:"D4",fresh=lambda:True,may_capture=lambda k:True)

    def value(self,**changes):
        return window(self.r,P,NS(parallel=True),("D4","D3"),dict(check_pair_window=True,**changes))

    def test_realistic_map_and_existing_transit_retain_favorable_reference(self):
        self.assertEqual(self.value(required_transit=True),(True,"preserve-intermediate"))
        self.platform.fixed_until_movement=False
        self.assertEqual(self.value(),(True,"mutable-map"))
        self.query.assert_not_called()
        self.platform.fixed_until_movement=True
        self.assertEqual(self.value(),(False,"stationary-denial"))
        self.query.side_effect=None
        self.assertEqual(self.value(),(True,"direct"))

    def test_hold_for_unrecognized_errors_or_stale_state(self):
        for err in (RuntimeError(),KeyError(),ValueError()):
            self.query.side_effect=err
            self.assertTrue(self.value()[0])
        self.r.fresh=lambda:False
        self.query.side_effect=Unobserved("disabled")
        self.assertTrue(self.value()[0])

    def test_no_overlap_for_a_closed_grant(self):
        self.assertEqual(window(self.r,replace(P,advance=False),NS(parallel=True),
                                ("D4","D3"),{}),(False,"no-concurrent-grant"))
        self.query.assert_not_called()
