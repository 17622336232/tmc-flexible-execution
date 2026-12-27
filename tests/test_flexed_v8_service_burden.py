import csv
from pathlib import Path
from types import SimpleNamespace as Bag
from unittest import TestCase

from scripts.flexed_v8_service_burden import confirmation,SITES,agenda
from scripts.flexed_v8_burden_audit import boundary,charged,crossover,family


def exposure():
    photos=[dict(view=k,image_id="i"+k) for k in SITES]
    return dict(question_photos=photos,current_image_id=photos[-1]["image_id"],
                recent_images=photos[:-1])


def camera():
    return Bag(calls=2,ends={1:3.,2:9.},request_budget=Bag(limit=14),wall_seconds=7.,
               env=Bag(now=9.,spans=[(0.,3.,"model",1),(5.,9.,"model",2),(6.,8.,"flight",2)]))


class Exposure(TestCase):
    def test_attachment_roles_not_interchangeable(self):
        a=exposure()
        self.assertEqual(family(a),"current")
        a.pop("current_image_id")
        with self.assertRaises(ValueError):
            family(a)
        a["recent_images"]=a["question_photos"]
        self.assertEqual(family(a),"stored")
        with self.assertRaises(ValueError):
            family(dict(a,records=[{"object_id":"S2"}]))

    def test_confirmation_requires_same_question_and_evidence(self):
        a=dict(image_sha256=["u","v","w","x"],input=exposure(),return_monotonic_seconds=4.)
        b=dict(a,dispatched_monotonic_seconds=5.,wall_seconds=7.)
        marks=[dict(event="clarify-existing",call=3)]
        self.assertIsNone(charged(a,b,[]))
        self.assertEqual(charged(a,b,marks),7.)
        for item in (dict(image_sha256=["u","v","x","w"]),dict(dispatched_monotonic_seconds=3.),
                     dict(input={"question_photos":[]}),dict(wall_seconds=float("nan"))):
            with self.assertRaises(ValueError):
                charged(a,dict(b,**item),marks)

    def test_exposed_time_after_original_window(self):
        c=camera()
        confirmation(c,7.)
        self.assertEqual(c.env.spans,[(0.,3.,"model",1),(5.,16.,"model",2),(6.,8.,"flight",2)])
        self.assertEqual((c.env.now,c.ends[2],c.request_budget.limit,c.calls,c.wall_seconds),
                         (16.,16.,13,2,14.))

    def test_overshoot_and_last_budget_cannot_hide_a_retry(self):
        for issue in ("late","absent","exhausted","invalid"):
            c=camera()
            if issue=="late":
                c.env.now=10.
            if issue=="absent":
                c.env.spans=[]
            if issue=="exhausted":
                c.request_budget.limit=2
            with self.assertRaises(ValueError):
                confirmation(c,46. if issue=="invalid" else 7.)
            self.assertEqual(c.ends[2],9.)

    def test_reversal_is_only_a_sensitivity_axis(self):
        self.assertAlmostEqual(crossover(4.,-6.),.4)
        for a,b in ((0.,-1.),(1.,2.),(2.,float("nan"))):
            with self.assertRaises(ValueError):
                crossover(a,b)
        with Path("docs/FLEXED_V8_BURDEN_TABLE.csv").open() as f:
            raw=list(csv.DictReader(f))
        self.assertAlmostEqual(boundary(raw)["break_even"],.268756,places=5)
        with self.assertRaises(ValueError):
            boundary(raw+raw)
        self.assertEqual(len(list(agenda())),320)

    def test_published_shapes_preserve_denominators(self):
        with Path("docs/FLEXED_V8_BURDEN_SHAPES.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(sum(int(x["requests"]) for x in rows),75)
        self.assertFalse(any(int(x["priced"]) for x in rows if x["shape"]=="stored" or x["era"]=="new"))
        self.assertEqual(sum(int(x["confirmed"]) for x in rows),1)
        self.assertEqual(sum(int(x["timeout"]) for x in rows),1)
