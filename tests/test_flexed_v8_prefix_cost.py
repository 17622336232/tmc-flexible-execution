"""Limits of comparing interrupted field inspections with a full legal program."""
from csv import DictReader
from pathlib import Path
from types import SimpleNamespace as Bag
from unittest import TestCase
from unittest.mock import patch

from scripts import flexed_v8_prefix_cost as c
from scripts.flexed_v8_prefix_evidence import Cut,until,ORDER,book,PACK
from research.flexed_v8.experience import Price


def each(values,*,missing=None):
    obs=[dict(status="complete",scope="instrument",outcome=[v]) for v in values]
    if missing:
        obs.append(dict(status=missing,scope="instrument",outcome=[]))
    return dict(status=missing or "complete",scope="instrument",
                observations=obs,values=[] if missing else list(values),
                duration=[5.]*len(obs),write_s=[1.]*len(obs))


class ConservativePrefix(TestCase):
    def test_divergence_does_not_supply_a_failed_suffix(self):
        lost=each([False,True],missing="timeout")
        lost["duration"][-1]=45.
        self.assertEqual(c.observed_cost(lost,Cut(2,False,"interleaved"),48,bool),10.)
        self.assertEqual(c.observed_cost(lost,Cut(1,False,"changed"),48,bool),5.)
        self.assertEqual(c.observed_cost(lost,Cut(3,True,"matched"),48,bool),10.)
        # No affirmative reading means an immediate call may still be the same.
        lost["observations"][1]["outcome"]=[False]
        self.assertEqual(c.observed_cost(lost,Cut(3,True,"matched"),48,bool),55.)
        with self.assertRaises(ValueError):
            c.observed_cost(lost,Cut(2,True,"invented"),48,bool)

    def test_witness_does_not_invent_or_rescue_an_answer(self):
        bad=each([False],missing="unresolved")
        complete=each([False]*4)
        p=Bag(order=ORDER,gated=True)
        s=Bag(matches=bool,first="status",valid=lambda k,v:type(v) is bool,
              released=lambda order,d:{k for k,v in d.items() if v})
        def check(rows,conflict=False):
            return c.witness(p,s,dict(disagreement=conflict,each=rows,together=[]),
                             bad,Cut(2,True,"matched"),dict(service_bound=48.))
        self.assertEqual(check([bad,complete]),10.)
        self.assertEqual(bad["values"],[])
        for incompatible in ([bad],[bad,each([False,True,False,False])],
                             [bad,complete,each([True,False,False,False])]):
            with self.assertRaises(ValueError):
                check(incompatible)
        with self.assertRaises(ValueError):
            check([bad,complete],True)
        bad["observations"][0]["outcome"]=[True]
        with self.assertRaises(ValueError):
            check([bad,complete])

    def test_partial_never_returns_gain_or_proves_missing_moving_success(self):
        for spent in (0.,5.,45.):
            ref,moving,group=c.partial_prices(spent,7.,600.)
            self.assertEqual(ref,Price(spent,600.,0.,1.))
            self.assertEqual(moving,Price.unknown(600.))
            self.assertLessEqual(ref.lower-group.upper,0.)
            self.assertGreaterEqual(group.upper,7.)
            self.assertEqual(c.partial_prices(spent,7.,600.,follow_exposure=True)[-1],
                             Price.unknown(600.))
        with self.assertRaises(ValueError):
            c.partial_prices(650.,1.,600.)

    def test_known_ceiling_not_an_extra_layout(self):
        with patch.object(c,"prior_decision",return_value={"why":"insufficient","blocks":3}), \
             patch.object(c.pt,"checks",return_value=True),patch.object(c,"price") as p:
            q=c.decide(Bag(named=False,gated=True,batch=False,collective=False),
                       None,None,None,dict(order_safe=True,matched_direct_prefix=True,
                       min_rows=4,compute_ms=40),None,cuts={"known":True})
            self.assertEqual(q["why"],"insufficient")
            p.assert_not_called()

    def test_request_order_counterexample(self):
        s=tuple((k,) for k in ORDER)
        immediate=(s[0],("D1",))+s[1:]
        postponed=s+(("D1",),)
        self.assertEqual(until(immediate,postponed),1)
        self.assertEqual(until(postponed,s),4)
        self.assertEqual(until(s[:2]+(("D2",),)+s[2:],s),2)
        with Path("docs/FLEXED_V8_PREFIX_PROGRAMS_OBSERVED.csv").open() as f:
            x={(int(r["layout"]),r["arm"]):r for r in DictReader(f)}
        self.assertEqual(x[63,"typefly"]["error_in_survey_order"],"False")
        self.assertEqual(x[63,"typefly"]["survey_signature"],"2")
        self.assertEqual(x[85,"flexed"]["through_survey"],"True")
        self.assertEqual(x[85,"typefly"]["immediate_order"],"True")
        self.assertEqual(x[85,"srdrone"]["full_batch"],"True")
        self.assertEqual(x[82,"typefly"]["failures"],"1")

    def test_archived_registered_exposures(self):
        if not PACK.is_file():
            self.skipTest("Requires original signed pressure measurements")
        checks=book()
        self.assertEqual(len(checks),5)
        self.assertEqual([(v.count,v.issue) for v in checks.values() if not v.full],
                         [(2,"detail-in-records")])

    def test_two_complete_offline_grids_and_no_borrowed_results(self):
        with Path("docs/FLEXED_V8_PREFIX_PROGRAMS_TIMES.csv").open() as f:
            times=list(DictReader(f))
        self.assertEqual([int(v["newly_simulated"]) for v in times],[160,980,160,980])
        self.assertTrue(all(int(v["new_model_requests"])==0 for v in times))
        with Path("docs/FLEXED_V8_PREFIX_PROGRAMS_DATA.csv").open() as f:
            panel=list(DictReader(f))
        for mode in ("empirical","independent"):
            total=[v for v in panel if v["clock"]=="all" and int(v["task"])==0 and v["policy"]==mode]
            for arm in ("flexed","previous","deployed","srdrone","typefly"):
                self.assertEqual(sum(int(v["rows"]) for v in total if v["arm"]==arm),1140)
