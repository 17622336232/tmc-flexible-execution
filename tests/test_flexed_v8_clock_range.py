"""Agreement with an independent grid, continuum bounds and clock retention."""
from itertools import product
from unittest import TestCase

from scripts.flexed_v8_clock_range import blocked,cells,cohort,compare,profile,segment
from scripts.flexed_v8_mobile_analysis import overlap_at


def one(role,duration,legs,stream=False):
    event=segment(0.,duration,legs,stream)
    return dict(event,time=duration,role=role)


def sample(fixed,jobs):
    return dict(passed=True,original=fixed+sum(blocked(q,q["time"]) for q in jobs),
                costs=jobs,fixed=fixed)


class Bounds(TestCase):
    def test_intersection_uses_actual_milestones(self):
        body=[(1.,2.2),(3.3,4.1),(5.,10.)]
        for stream in (False,True):
            v=segment(0.,6.,body,stream)
            for i in range(1,91):
                instant=i/10.
                observed=overlap_at([(0.,6.,"model",1)],body,"typefly" if stream else "flexed",instant)
                self.assertAlmostEqual(blocked(v,instant),instant-observed)
        self.assertRaises(ValueError,segment,0.,6.,[(1.,3.),(2.,4.)],False)
        self.assertRaises(ValueError,segment,1.,6.,[(.5,3.)],False)

    def test_extrema_contain_dense_grid_and_equal_finite_vertices(self):
        a=sample(17.,[one("entry",6.,[]),one("S3",6.,[(.1,4.4),(5.,8.)]),one("D1",6.,[])])
        b=sample(19.,[one("entry",6.,[(1.,5.4)],True),one("S1",5.,[]),one("S1",5.,[]),
                      one("D1",6.,[(.1,3.),(4.73,6.)])])
        values=[]
        for scheme in ("one","stage","stage-width"):
            out=compare(a,b,scheme)
            points=cells(a,b,scheme,3.5,9.)
            ratios=[]
            for combo in product(*points.values()):
                x,y=17.+sum(r[1] for r in combo),19.+sum(r[2] for r in combo)
                ratios.append(1-x/y)
            self.assertAlmostEqual(out["least"]["fraction"],min(ratios))
            self.assertAlmostEqual(out["most"]["fraction"],max(ratios))
            values.append((min(ratios),max(ratios)))
        for i in range(2):
            self.assertLessEqual(values[i+1][0],values[i][0]+1e-9)
            self.assertGreaterEqual(values[i+1][1],values[i][1]-1e-9)
        for i in range(3500,9001):
            t=i/1000.
            gain=1-(a["fixed"]+sum(blocked(q,t) for q in a["costs"]))/(b["fixed"]+
                    sum(blocked(q,t) for q in b["costs"]))
            self.assertTrue(values[0][0]-1e-9<=gain<=values[0][1]+1e-9)

    def test_history_images_are_a_separate_sensitivity(self):
        q=one("D1",5.,[])
        a=sample(22.,[dict(q,attachments=3),dict(q,attachments=4)])
        b=sample(22.,[dict(q,attachments=1),dict(q,attachments=1)])
        self.assertEqual(compare(a,b,"stage-width")["least"]["fraction"],0.)
        r=compare(a,b,"stage-width-images")
        self.assertEqual(set(r["grid"]),{"D1-i1","D1-i3","D1-i4"})
        self.assertAlmostEqual(r["least"]["fraction"],1.-40./29.)
        self.assertAlmostEqual(r["most"]["fraction"],1.-29./40.)
        self.assertRaises(ValueError,compare,sample(9.,[q]),a,"stage-width-images")

    def test_record_only_turn_uses_a_separate_role_if_requested(self):
        slot=one("S1",5.,[])
        x=sample(22.,[dict(slot,attachments=3,continuation=False)])
        y=sample(22.,[dict(slot,attachments=3,continuation=True)])
        self.assertAlmostEqual(compare(x,y,"stage-width-images")["least"]["fraction"],0.)
        extra=compare(x,y,"stage-width-images-intent")
        self.assertEqual(set(extra["grid"]),{"S1-i3","S1-i3-post-record"})
        self.assertAlmostEqual(extra["least"]["fraction"],1.-31./25.5)

    def test_matched_layouts_keep_failures_and_different_clocks(self):
        slot=dict(one("S1",6.,[]),attachments=2,continuation=False)
        def trial(n):
            row=sample(15.,[slot]*n)
            return dict(row,accounted=row["original"],outside_scenario=0)
        lost=dict(passed=False,accounted=720.)
        runs=dict(A=dict(flexed=trial(1),ref=trial(2)),B=dict(flexed=trial(2),ref=trial(1)),
                  C=dict(flexed=lost,ref=trial(1)),D=dict(flexed=trial(1)))
        g=cohort(runs,"ref")
        self.assertEqual((g["matched"],g["used"],g["flexed"]["complete"]),(3,3,2))
        self.assertEqual(g["flexed"]["capped_s"],720.)
        self.assertAlmostEqual(g["saved_ratio"],1-(21+27+720)/(27+21+21))
        self.assertEqual(g["timing_only_s"],0.)
        p=cohort(runs,"ref",conditional=True)
        self.assertEqual(p["used"],2)
        candidates=[1-(30+x+2*y)/(30+2*x+y) for x,y in product((3.5,9.),repeat=2)]
        self.assertAlmostEqual(p["least"],min(candidates))
        self.assertAlmostEqual(p["most"],max(candidates))
        self.assertEqual(cohort({"D":runs["D"]},"ref")["matched"],0)

    def test_failure_never_becomes_complete(self):
        v=compare(dict(passed=False,accounted=720.),dict(passed=True,accounted=64.),"stage")
        self.assertFalse(v["available"])
        self.assertEqual(v["difference_in_restricted_seconds"],-656.)
        self.assertEqual(profile(dict(input=dict(geometry=dict(station="D1"),question_photos=[{},{}])),4),"D2")
        self.assertEqual(profile(dict(input=dict(geometry=dict(station="S6"),pending_surveys=[{}, {}, {}])),3),"S3")
        self.assertEqual(profile(dict(input=dict(geometry=dict(station="H"))),4),"home")
