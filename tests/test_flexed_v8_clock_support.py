"""Synthetic earlier clocks only. Never infer support from the next answer."""
from copy import deepcopy
from math import nan
from unittest import TestCase

from research.flexed_v8.clock_support import checked,strata
from research.flexed_v8.landed_order import choose
from test_flexed_v8_landed_order import paired,STATE,POSES,OPT


def samples(n=18,home=15.):
    h=paired()
    source=h["read_pairs"][0]
    h.update(read_pairs=[],two_released=[])
    for i in range(n):
        layout="prior"+str(i)
        h["read_pairs"].append(dict(source,layout=layout,images=[3,3+i%2],
                                observed=["D6","D3"],other="D3"))
        h["two_released"].append(dict(group=layout,block="b",call=1,duration=5.,status="continues"))
    h["release_routes"]["6"]["D6>H"].update(min=home,max=home)
    return h


def pick(h,**opt):
    return choose(STATE,"D3",POSES,h,dict(dict(OPT,safe_pair_evidence=True),**opt),"flexed")


class Evidence(TestCase):
    def test_unconfirmed_layout_direction_or_malformed(self):
        h=samples()
        self.assertTrue(checked(h,STATE.order,OPT))
        for delta in (dict(observed=["D3","D6"]),dict(observed=["D5","D5"],other="D5"),
                      dict(images=[3,True]),dict(images=[3,5]),dict(times=[5.,nan]),
                      dict(call=0),dict(status="partial"),dict(times=[5.,7.],observed=["D6"])):
            z=deepcopy(h)
            z["read_pairs"][0].update(delta)
            self.assertFalse(checked(z,STATE.order,OPT))
        h["two_released"].pop()
        self.assertFalse(checked(h,STATE.order,OPT))
        self.assertEqual(pick(h)["selected"],"D3")

    def test_no_extra_credit_needed_when_serial_is_enough(self):
        q=pick(samples(home=17.))
        self.assertEqual(q["selected"],"D6")
        self.assertEqual(q["price"]["support"],"independent-serial")
        self.assertLessEqual(q["price"]["gain_s"],q["price"]["serial_s"])
        self.assertFalse(q["price"]["conditional_credit_used"])
        self.assertEqual(pick(samples(home=17.),ordering_extra_risk=.0001)["selected"],"D3")

    def test_paired_gain_must_pay_unseen_full_recovery(self):
        for n,expected in ((18,"D3"),(160,"D6")):
            h=samples(n)
            self.assertEqual(pick(h,safe_pair_evidence=False)["selected"],"D6")
            q=pick(h)
            self.assertEqual(q["selected"],expected)
            price=q["price"]
            self.assertEqual(price["support"],"matched-both-widths")
            self.assertLess(price["gain_s"],price["unguarded_s"])
            self.assertEqual(len(price["comparison"]["strata"]),4)
            self.assertGreaterEqual(price["comparison"]["recovery_s"],54.)
            self.assertFalse(checked(paired(),STATE.order,OPT))

    def test_images_and_devices_both_must_match(self):
        for row_change in (dict(images=[3,3]),dict(observed=["D6","D1"],other="D1")):
            h=samples()
            for r in h["read_pairs"]:
                r.update(row_change)
            q=pick(h)
            self.assertEqual(q["why"],"insufficient-comparable-reads")
            self.assertEqual(q["selected"],"D3")

    def test_interruptions_and_assignment(self):
        h=samples()
        ref=pick(h,safe_pair_evidence=False)["price"]
        def run():
            self.assertTrue(checked(h,STATE.order,OPT))
            return strata(h["read_pairs"],"D3","D6",ref,h["photos"],OPT)
        h["read_pairs"][0].update(times=[45.],images=[3],observed=["D6"],status="timeout")
        h["two_released"][0].update(status="timeout",duration=45.)
        h["read_pairs"][1].update(times=[5.,45.],status="timeout")
        a=run()
        self.assertEqual([v["interruptions"] for v in a["strata"]],[1,1,2,2])
        for r,lead in zip(h["read_pairs"][2:],h["two_released"][2:]):
            r.update(times=list(reversed(r["times"])),other="D6",observed=["D3","D6"])
            lead.update(duration=r["times"][0])
        self.assertAlmostEqual(run()["lower_s"],a["lower_s"])

    def test_same_layout_does_not_buy_support(self):
        h=samples()
        for i,(x,y) in enumerate(zip(h["read_pairs"],h["two_released"])):
            x.update(layout="layout",block=str(i))
            y.update(group="layout",block=str(i))
        self.assertTrue(checked(h,STATE.order,OPT))
        result=strata(h["read_pairs"],"D3","D6",pick(samples(),safe_pair_evidence=False)["price"],
                      h["photos"],OPT)
        self.assertEqual(result["why"],"insufficient-comparable-reads")
