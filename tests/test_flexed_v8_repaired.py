"""No positive comparison or new layout may come from a rejected single."""
from copy import deepcopy
from csv import DictReader
from dataclasses import replace
from pathlib import Path
from unittest import TestCase,skipUnless

from research.flexed_v8 import panel_timing as pt
from research.flexed_v8.repaired_reference import Reference,canonical,signature,bound
from scripts.flexed_v8_live_slots import controls,study
from scripts.flexed_v8_recovered_clocks import history,changes,recover
from scripts.flexed_v8_bundle_results import prefix_check
from test_flexed_v8_mixed_work import case


def setup():
    p,b,_=case(82)
    s=b.schema
    vals=(True,)*4
    entry=dict(scope="instrument",status="unresolved",duration=[4.],write_s=[1.],values=[],
               observations=[dict(scope="instrument",status="unresolved",outcome=[])])
    r=Reference("A",s.first,signature(s),p.order,canonical(entry),(2,4,5,6),(3,4,5,6),
             (4.,)*4,(1.,)*4,tuple(c*64 for c in "abcd"),vals,(6.,),5)
    return p,s,dict(field=s.first,block="A",each=[entry],together=[],disagreement=False,
                    recovered_reference={0:r})


def complete(width):
    return dict(scope="instrument",status="complete",values=[True]*4,
                duration=[5.]*width,write_s=[1.]*width,
                observations=[dict(scope="instrument",status="complete",outcome=[True]*(4//width))
                              for _ in range(width)])


class Repaired(TestCase):
    def test_no_denominator_dilution_of_a_negative_clean_cell(self):
        p,s,a=setup()
        opt=dict(controls(study(82))["policy"],reference_stress=True)
        group=dict(complete(1),duration=[12.])
        safe=dict(complete(4),duration=[3.25]*4)
        bad=dict(complete(4),duration=[2.]*4)
        a["each"].append(bad)
        panels=[dict(field=s.first,block=k,each=[safe],together=[group],disagreement=False)
                for k in "BCDE"]
        for align in (True,False):
            values,report=pt.transport_window([*panels,a],s.first,p,s,(0.,)*3,{0:(0.,0.)},
                                             dict(opt,count_matched_tail=align))
            self.assertAlmostEqual(report["clean_stress_s"],0.)
            self.assertAlmostEqual(report["augmented_stress_s"],.4)
            self.assertAlmostEqual(sum(v.weight*v.outcome[0] for v in values),0.)
            if align:
                self.assertAlmostEqual(report["cross_count_stress_s"],0.)

    def test_shortened_reference_or_implicit_true_is_not_evidence(self):
        p,s,a=setup()
        sample=a["each"][0]
        for change in (dict(observations=[]),dict(scope="controller"),dict(values=[True])):
            x=dict(sample,**change)
            b=replace(a["recovered_reference"][0],prefix=canonical(x))
            self.assertIsNone(bound(dict(a,each=[x],recovered_reference={0:b}),0,s,p,48))

    @skipUnless(Path("outputs/flexed-v8/row-cross75/typefly/digests.json").exists(),"Private images")
    def test_qualified_or_different_recheck_and_unsigned_clock_are_not_receipts(self):
        from scripts.flexed_v8_recovered_clocks import issued,records,robot,lines
        folder,cfg,schema=records(75)
        owner=folder/"typefly"
        logs=lines(robot(owner,"model_calls.jsonl"))
        events=lines(robot(owner,"scheduler.jsonl"))
        def apply(log):
            return issued(owner,{},schema,cfg["instruction"],("S1","S2","S3","S4"),log,events)
        self.assertEqual(apply(logs)["resolved"],(2,4,5,6))
        for modify in (lambda c:c[3]["output"]["records"][0]["facts"].update(blocked=1),
                       lambda c:c[3]["output"]["records"][0].update(uncertain=True),
                       lambda c:c[3]["connection_phase_seconds"].clear(),
                       lambda c:c[3].update(instructions_sha256=c[2]["instructions_sha256"]),
                       lambda c:c[4]["input"]["records"][1]["facts"].update(blocked=1),
                       lambda c:c[2]["output"]["records"][0].update(uncertain=True)):
            raw=deepcopy(logs)
            modify(raw)
            with self.assertRaises(ValueError):
                apply(raw)

    def test_hold_chronology_fixed_and_only_the_recovered_role_changes(self):
        with open("docs/FLEXED_V8_REFERENCE_DECISIONS.csv") as f:
            rows={(v["task"],v["treatment"]):v for v in DictReader(f)}
        changed=[n for n in map(str,range(81,88)) if rows[n,"off"]["width"]!=rows[n,"on"]["width"]]
        self.assertEqual(changed,["82"])
        with open("docs/FLEXED_V8_REFERENCE_ROBUST.csv") as f:
            adverse={r["case"]:r for r in DictReader(f) if r["stage"]=="before-second" and r["task"]=="82"}
        self.assertLess(float(adverse["observed"]["worst_count"]),0.)
        self.assertEqual(adverse["lost"]["width"],"1")
        self.assertLess(float(adverse["lost"]["remaining"]),720.)

    def test_clock_does_not_change_its_source_or_turn_into_a_clean_pair(self):
        p,s,a=setup()
        x=bound(a,0,s,p,48)
        self.assertEqual(x["status"],"reference-bound")
        self.assertFalse(pt.valid_shape(x,4,48))
        self.assertEqual(pt.difference(x,{"duration":[5.]},(2.,)*3,0.,0.)[0],0.)
        self.assertLess(pt.difference(x,{"duration":[18.]},(2.,)*3,0.,0.)[0],0.)
        self.assertEqual(a["each"][0]["status"],"unresolved")
        self.assertFalse(a["each"][0]["values"])

    def test_malformed_witness_does_not_release_the_reference(self):
        p,s,a=setup()
        for key,val in dict(block="B",field="cracked",instruction="new",
                   sources=("b"*64,)*4,order=p.order[::-1],clocks=(9.,)*4,writes=(0.,)*4,
                   readings=(True,0,True,False),extra=(),first=(2,2,5,6),resolved=(4,4,5,6),
                   prefix="changed",original_calls=6).items():
            false=replace(a["recovered_reference"][0],**{key:val})
            self.assertIsNone(bound(dict(a,recovered_reference={0:false}),0,s,p,48),key)
        self.assertIsNone(bound(dict(a,together=[complete(1)]),0,s,p,48))
        self.assertIsNone(bound(a,0,s,replace(p,order=p.order[::-1]),48))

    def test_extra_only_stresses_existing_coverage(self):
        p,s,a=setup()
        opt=controls(study(82))["policy"]
        panels=[dict(field=s.first,block=name,each=[complete(4)],together=[complete(1)],
                     disagreement=False) for name in ("B","C","D","E")]
        def stress():
            return pt.transport_window([*panels,a],s.first,p,s,(3.,)*3,
                      {0:(0.,0.)},dict(opt,reference_stress=True,count_matched_tail=True))
        self.assertFalse(stress()[0])
        a["each"].append(complete(4))
        record=deepcopy(a)
        q,info=stress()
        self.assertTrue(q)
        self.assertEqual(info["recovered_references"],1)
        self.assertEqual(a,record)
        trusted,report=pt.historical_pairs([*panels,a],s.first,4,uniform=True)
        self.assertEqual(len(trusted),4)
        self.assertEqual(report["blocks"],4)
        a["recovered_reference"][0]=replace(a["recovered_reference"][0],readings=(True,False,True,True))
        self.assertFalse(stress()[0])

    def test_whole_row_has_a_recorded_commitment_not_a_missing_pair(self):
        initial=dict(task=86,mask="0011",fixture="0101",phase="ordinary",arm="automatic",
                     first=dict(changed=True,why="paired-bound"),width=4,calls=2,
                     reviewed=True,observed=[["S1","S2","S3","S4"]],
                     lookups=[[1,"bundle-check",None,[],[],[]]])
        seen={}
        prefix_check(initial,seen)
        self.assertEqual(len(seen),2)
        for mismatch in (dict(width=1),dict(reviewed=False),dict(first=dict(changed=False)),
                         dict(observed=[["S1","S3","S4"]]),dict(calls=3)):
            with self.assertRaises(ValueError):
                prefix_check(dict(initial,**mismatch),{})

    def test_an_incomplete_reference_is_not_a_timing_reward(self):
        def csv(name):
            with open("docs/FLEXED_V8_REFERENCE_"+name+".csv") as f:
                return list(DictReader(f))
        q=csv("QUOTES")
        self.assertTrue(all(int(r["direct_preferred"])==0 for r in q))
        cases={v["case"]:v for v in q if v["task"]=="82" and v["stage"]=="before-second"}
        self.assertEqual(cases["observed"]["width"],"4")
        self.assertEqual(cases["lost"]["width"],"1")
        self.assertEqual(cases["stream"]["paired_bound"],cases["observed"]["paired_bound"])
        self.assertEqual(len(csv("MISSED")),3)
        self.assertTrue(all(i["old_clipped"]=="1" for i in csv("MISSED")))

    @skipUnless(Path("outputs/flexed-v8/row-cross75/typefly/digests.json").exists(),"Private images")
    def test_actual_source_hash_and_prefix_match(self):
        stages,table,_=history()
        before=changes(dict(stages)["before-second"],table,"checked")
        past,audit=recover(before)
        self.assertEqual(sum(x["admitted"] for x in audit),2)
        self.assertEqual(sum(x["additional"] or 0 for x in audit),8)
        self.assertEqual(len(before["series"]),len(past["series"]))
        for a,b in zip(past["series"],before["series"]):
            self.assertEqual({k:v for k,v in a.items() if k!="recovered_reference"},b)
