from dataclasses import replace
from types import SimpleNamespace
import unittest

from research.flexed_v8.experience import Sample,Price
from scripts.flexed_v8_matched_programs import (pressures,stamp,paid_prefix,select,
          expand,average)
from scripts.flexed_v8_authorized_order import authorized
from scripts.flexed_v8_mission_protocol import controls,study
from scripts.flexed_v8_material_protocol import controls as old
from scripts.flexed_v8_joint_protocol import study as source

OPT=dict(min_rows=4,resamples=8,margin=.25,compute_ms=40)
Y=dict(status="complete",duration=(8.,))


class ProgramAccounting(unittest.TestCase):
    def price(self,**options):
        x=dict(status="complete",duration=(5.,5.,5.,5.),write_s=(1.,1.,1.,1.))
        default=dict(legs=(4.,4.,4.),extra=0.,loss=0.,budget=600.,
                     equivalent=True,committed=False)
        return stamp(options.pop("x",x),Y,**dict(default,**options))

    def test_unsupported_price_cannot_win(self):
        a,b,c=self.price(equivalent=False)
        self.assertEqual(b,Price.unknown(600.))
        self.assertEqual(c,Price.unknown(600.))
        r=select({"unsupported":[Sample("x","x",1.,(a,b,c))]},OPT)
        self.assertEqual(r["selected"],"direct")
        self.assertEqual(r["scores"]["together"]["risk_delta"],1.)

    def test_timeout_does_not_grant_savings(self):
        for common in (True,False):
            x=dict(status="timeout",paid=(12.,common))
            a,b,c=self.price(x=x)
            self.assertGreaterEqual(c.upper,a.lower)
            self.assertEqual(b.failure_high,1.)
            self.assertEqual(a.failure_low,float(common))
        x=dict(status="timeout",duration=(4.,5.,45.),observations=[
            dict(status="complete",outcome=[0]),dict(status="complete",outcome=[1]),
            dict(status="timeout",outcome=[])])
        p=SimpleNamespace(collective=False,gated=True)
        self.assertEqual(paid_prefix(x,p,SimpleNamespace(matches=bool),OPT),(9.,False))
        p.collective=True
        self.assertEqual(paid_prefix(x,p,None,OPT),(9.,True))

    def test_common_exposure_charged_once(self):
        a,b,c=self.price(loss=.2)
        self.assertAlmostEqual(c.lower,126.4)
        self.assertAlmostEqual(b.lower,a.lower)
        self.assertAlmostEqual(a.lower-c.lower,.8*12.)
        self.assertEqual(c.failure_high,.2)
        self.assertEqual(self.price(committed=True)[1].lower,8.)
        self.assertEqual(self.price(committed=False)[1].lower,20.)
        self.assertEqual(self.price(loss=1.)[1],Price.unknown(600.))

    def test_whole_layout_and_shared_stress(self):
        prices=[self.price(loss=.1,extra=k) for k in (0.,1.,2.,3.,4.)]
        a=[Sample(str(i),"abcdd"[i],(12.,7.,9.,12.,4.)[i],x,weight=.5 if i>2 else 1.)
              for i,x in enumerate(prices)]
        past=pressures(a,OPT)
        self.assertEqual({r.key for r in past["slow"]},{"0","3","4"})
        total=average(past["slow"])
        self.assertEqual(total,average(list(reversed(past["slow"]))))
        self.assertEqual(select(past,OPT),select(pressures(a[::-1],OPT),OPT))

    def test_unknown_stream_cannot_be_inserted_as_zero(self):
        f=dict(scope="instrument",observations=[],status="unresolved")
        with self.assertRaises(ValueError):
            expand([dict(block="A",each=[f],together=[])],dict(service_bound=45.,min_rows=4))


class AdvisoryContract(unittest.TestCase):
    def test_no_independent_grant_preserves_order(self):
        for n in (77,78,79):
            c=source(n)
            self.assertFalse(authorized(c["instruction"],old(c),"after_survey 可写另一视角的偏好顺序"))

    def test_no_grafting_an_existing_grant(self):
        c=study(96)
        s=controls(c)
        phrase="after_survey 可写另一视角的偏好顺序"
        self.assertTrue(authorized(c["instruction"],s,phrase))
        self.assertFalse(authorized(c["instruction"]+" 必须依次检查",s,phrase))
        self.assertFalse(authorized(c["instruction"],s,""))
        for change in (dict(independent_follow=False),dict(defer=False),dict(parallel=False)):
            self.assertFalse(authorized(c["instruction"],dict(s,
                     timing_scope=replace(s["timing_scope"],**change)),phrase))
