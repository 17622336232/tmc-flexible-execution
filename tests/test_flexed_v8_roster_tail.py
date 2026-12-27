"""Final-station uncertainty is still a live observation, never a fact."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8.dual_sensor import PairLedger,TwoViews
from research.flexed_v8.finite_search import unique_remaining,same_success,reader_id
from research.flexed_v8.paired_choice import Plan
from scripts.flexed_v8_first_goal import SITES,initial
from scripts.flexed_v8_goal_trials import same_start,agenda,ARMS


class Tail(TestCase):
    def setUp(self):
        self.p=Plan(SITES,tuple("D"+k[1:] for k in SITES),False,False,True,False,True,True,(),"epoch")
        self.spec=TwoViews(("A","B","C","D"),"D",("extinguisher_present",))
        self.book=PairLedger(SITES,"epoch",schema=self.spec)
        for i,k in enumerate(SITES[:-1]):
            self.book.rows[k]=dict(object_id=k,evidence_image_id="photo-"+k,
                         facts=dict(reading=dict(asset_id=self.spec.registry[i],possible=False)))
        self.rows=[dict(rank=rank,field="identity_match",outcome=[True],reader=reader_id(self.spec),n=1,
                         write_s=1.,duration=3.+j,block=str(j),status="complete")
                    for j,rank in enumerate((1,1,2,4,4))]
        self.options=dict(roster_tail=True,require_write=True,strict_search_history=True,
                      balance_layouts=True,service_bound=45.,min_rows=4,resamples=8)
        self.info=dict(age_from="local-write",field="identity_match",rank=4)

    def run_case(self,delay=0.,override=None):
        options=dict(self.options,remaining_proof=unique_remaining(self.p,self.book,("S4",)))
        options.update(override or {})
        return same_success(self.rows,self.p,self.spec,("S4",),self.book.facts,delay,options,self.info)

    def test_no_false_release(self):
        before=deepcopy(self.book.rows)
        worlds=list(self.p.active_bits(self.book.facts))
        groups,detail=self.run_case()
        self.assertEqual(set(v["S4"] for v in worlds),{False,True})
        self.assertEqual(detail["roster"],"same-success")
        self.assertEqual(detail["roster_exact"],2)
        self.assertAlmostEqual(groups["single-fast"][0].duration,2.)
        self.assertEqual([r.duration for r in groups["position-04"]],[5.,6.])
        self.assertEqual(self.book.rows,before)
        self.assertIsNone(self.spec.match(self.book))
        self.assertEqual([q.name for q in self.book.outstanding],["S4"])
        self.assertFalse(self.book.permits("H"))
        self.assertEqual(list(self.p.active_bits(self.book.facts)),worlds)

    def test_only_proven_scope_can_pool(self):
        for k in ("roster_tail","require_write","strict_search_history","balance_layouts","remaining_proof"):
            self.assertFalse(self.run_case(override={k:False})[0])
        self.assertFalse(unique_remaining(replace(self.p,epoch="other"),self.book,("S4",)))
        self.assertFalse(unique_remaining(replace(self.p,named=False),self.book,("S4",)))
        self.assertFalse(unique_remaining(self.p,self.book,("D4",)))
        self.book.rows["S3"]["evidence_image_id"]="photo-S1"
        self.assertFalse(self.run_case()[0])
        self.book.rows["S3"]["evidence_image_id"]="photo-S3"
        self.book.rows["S3"]["facts"]["reading"]["asset_id"]="B"
        self.assertFalse(self.run_case()[0])
        self.book.rows["S3"]["facts"]["reading"]["asset_id"]="C"
        self.book.conflict.add("S1")
        self.assertFalse(self.run_case()[0])
        self.book.conflict.clear()
        self.book.violations.append("bad")
        self.assertFalse(self.run_case()[0])

    def test_age_and_layout_floor(self):
        self.assertEqual(self.run_case(2.)[1]["roster_blocks"],4)
        self.assertFalse(self.run_case(3.)[0])
        self.rows[0]["block"]=self.rows[1]["block"]
        self.rows[2]["block"]=self.rows[1]["block"]
        self.assertFalse(self.run_case()[0])
        self.rows[-1]["rank"]=1
        self.rows[-2]["rank"]=1
        self.assertFalse(self.run_case()[0])

    def test_bad_terminal_measurement_retained(self):
        self.rows.append(dict(self.rows[0],status="timeout",write_s=None,outcome=[]))
        self.assertEqual(self.run_case()[1]["roster_unsent"],1)
        self.rows[-1]["write_s"]=1.
        self.assertFalse(self.run_case()[0])
        self.rows[-1]=dict(self.rows[0],status="unresolved")
        self.assertFalse(self.run_case()[0])
        self.rows[-1]=dict(self.rows[0],reader="unmatched")
        self.assertFalse(self.run_case()[0])
        self.rows[-1]=dict(self.rows[0],rank=4,outcome=[False])
        self.assertFalse(self.run_case()[0])

    def test_only_the_suggested_site_not_a_picture_as_fact(self):
        self.assertEqual(initial("original",{"action":{"type":"move","goal":"S3"}},{"S3":{}}),"S3")
        self.assertIsNone(initial("original",None,{}))
        self.assertIsNone(initial("original",{"action":{"type":"submit"}},{}))
        self.assertIsNone(initial("original",{"action":{"type":"move","goal":"S5"}},{"S3":{}}))

    def test_conserved_program_permutation(self):
        from xml.etree import ElementTree as E
        untouched=E.fromstring('<Sequence><Inspect name="S1"/><Visible name="found"/><Inspect name="D2"/></Sequence>')
        original={"srdrone":untouched,"typefly":(["i('S1');","?iv('found')==True{i('D2');}"],.81)}
        p=same_start(original,("S2","S1","S3","S4"))
        self.assertEqual(p["same-typefly"],(["i('S2');","?iv('found')==True{i('D1');}"],.81))
        self.assertEqual([v.get("name") for v in p["same-srdrone"]],["S2","found","D1"])
        self.assertEqual([v.get("name") for v in untouched],["S1","found","D2"])
        self.assertEqual(len(set(agenda())),len(ARMS)*40)
        with self.assertRaises(ValueError):
            same_start(original,("S2","S2","S3","S4"))
