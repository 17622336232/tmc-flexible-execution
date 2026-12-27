"""Time-bounded input and full-layout omission guards."""
from csv import DictReader
from pathlib import Path
from unittest import TestCase
from scripts.flexed_v8_forward_history import shape,index,restrict,summarize
from scripts.flexed_v8_forward_labels import enumerate_labels,moment
from research.flexed_v8.experience import Sample,windows,layout_stress


class Forward(TestCase):
    def test_equal_weight_is_not_equal_count(self):
        # The hardest outcome has a second observation. Its entire
        # layout always moves together even under adverse reassignment.
        group=[Sample(k,k,5.,(v,)) for k,v in zip("abc",(1.,2.,5.))]
        group.extend(Sample(str(i),"d",7.,(v,),weight=.5) for i,v in enumerate((-6.,-2.)))
        history=windows(group,n=8)
        before=enumerate_labels(history,.04)
        requested=layout_stress(history)
        self.assertEqual(sum(v.key=="0" for v in requested),sum(v.key=="1" for v in requested))
        self.assertEqual(len(before),24)
        current=enumerate_labels(dict(history,orbit=requested),.04)
        self.assertTrue(all(abs(v-min(before))<1.e-8 for v in current))

    def test_no_cross_layout_or_partial_sample(self):
        rows=[Sample(c,c,1.,(j,)) for j,c in enumerate("abcd")]
        base=windows(rows,n=3)
        self.assertRaises(ValueError,layout_stress,dict(base,empirical=rows+rows))
        self.assertRaises(ValueError,layout_stress,dict(base,**{"blocks-00":rows[:2]}))
        self.assertRaises(ValueError,layout_stress,dict(base,empirical=rows+[Sample("f","f",3.,(4.,),weight=.1)]))
        self.assertRaises(ValueError,layout_stress,dict(empirical=rows))

    def test_corrected_labels_preserve_the_entire_prior_pressure(self):
        def part(suffix):
            with Path("docs/FLEXED_V8_LAYOUT_"+suffix+".csv").open() as f:
                return {(r["cutoff"],r["template"]):r for r in DictReader(f)}
        old,new=map(part,("PRIOR","AFTER"))
        self.assertEqual(set(old),set(new))
        self.assertEqual(len(new),14)
        self.assertEqual(sum(int(v["labels"]) for v in new.values()),1200)
        for k,v in new.items():
            self.assertEqual(v["first"],old[k]["first"])
            if int(v["labels"])>0:
                self.assertEqual(v["minimum"],v["maximum"])
                self.assertEqual(v["minimum"],old[k]["minimum"])
                self.assertIn(int(v["adopt"]),(0,int(v["labels"])))

    def test_no_confusion_of_opposite_predicates(self):
        base=dict(scene="s",family="f",first="q",condition=dict(op="lt",value=3))
        self.assertEqual(shape(base),shape(dict(base,masked="unobserved",seed=0)))
        self.assertNotEqual(shape(base),shape(dict(base,condition=dict(op="gt",value=3))))

    def test_invalid_block_and_omission(self):
        self.assertRaises(ValueError,index,"-1")
        self.assertRaises(ValueError,index,"past-9999")
        a,b=(dict(block=k) for k in ("past-001","past-002"))
        bank=dict(series=[a,b],first_streams=dict(series=[a,b]))
        pruned=restrict(bank,omit=b["block"])
        self.assertEqual(pruned["first_streams"]["series"],[a])
        self.assertEqual(pruned["series"],[a])
        self.assertEqual(len(bank["series"]),2)
        self.assertRaises(ValueError,restrict,bank,omit="past-004")
        self.assertRaises(ValueError,restrict,dict(bank,series=[b,a]))

    def test_all_omissions_are_before_cutoff(self):
        with Path("docs/FLEXED_V8_FORWARD_PRICES.csv").open() as f:
            rows=list(DictReader(f))
        self.assertEqual(len(rows),322)
        seen=set()
        for r in rows:
            key=r["cutoff"],r["template"],r["scope"],r["omitted"]
            self.assertNotIn(key,seen)
            seen.add(key)
            if r["omitted"]:
                self.assertLessEqual(int(r["omitted"]),int(r["cutoff"]))
            if r["width"]=="4":
                self.assertTrue(r["checks"]=="True" and int(r["paired"])>=4)
                self.assertGreater(float(r["estimated_gain"]),.25)
        self.assertEqual(sum(not r["omitted"] for r in rows),28)
