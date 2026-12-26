"""Selection, risk and ledger invariants. Uses no network or real records."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8.paired_choice import first_batch
from research.flexed_v8.panel_timing import batch_overlap_bound
from scripts.flexed_v8_choice_trial import (BEFORE,MODEL,EFFORT,LIMIT,SCOPES,validate,VERSION,
            CLOSE_HASH,GROUPS,write,audit,receipt,digest_json,digest)
from scripts.flexed_v8_choice_gate import (causes,ARMS,by_arm,selected,signed_filter,study,decision,
                                          instrument,evaluate_suite,read)
from scripts.flexed_v8_field_protocol import controls
from test_flexed_v8_phase_timing import example
from test_flexed_v8_paired import P,PENDING,SPEC,GOALS


class InverseWidth(TestCase):
    def setUp(self):
        self.opt=dict(controls(study(86))["policy"],two_way_width=True,width_preference=True)
        self.scope=SimpleNamespace(combine=True,parallel=True,defer=True)
        self.plan=replace(P,batch=True)
        self.frame=replace(PENDING,pending=False)
        self.rows=[example(i) for i in range(4)]
        for row in self.rows:
            row["field"]=SPEC.name("S1")
            row["each"][0].update(duration=[3.]*4)
            row["together"][0].update(duration=[30.],write_s=[2.])
        self.costs=SimpleNamespace(goals=GOALS,prior={"stage_series":self.rows},shots=[.27])

    def quote(self,**options):
        return first_batch(self.plan,self.frame,SPEC,self.costs,dict(self.opt,**options),self.scope)

    def test_single_legal_prefix_cannot_consume_all_28_seconds(self):
        q=self.quote()
        self.assertAlmostEqual(q["max_batch_overlap_s"],15.79)
        self.assertEqual((q["changed"],q["selected"],q["set_deferred"]),(True,"each",True))
        self.assertTrue(q["reference"]["ok"] and q["proof"]["ok"])
        for r in self.rows:
            r["together"][0]["duration"]=[6.]
        self.assertFalse(self.quote()["changed"])

    def test_hold_without_history_or_grant(self):
        self.assertFalse(self.quote(disable_experience=True)["changed"])
        self.assertFalse(self.quote(disable_grouping=True)["changed"])
        self.assertFalse(self.quote(disable_defer=True)["changed"])
        self.frame=replace(self.frame,sends=7)
        self.assertFalse(self.quote()["changed"])
        self.assertEqual(self.quote()["why"],"joint-limit")
        self.frame=replace(self.frame,sends=13)
        self.scope.defer=False
        self.assertFalse(self.quote()["changed"])

    def test_explicit_moving_and_reading_constraints(self):
        self.scope.parallel=False
        self.assertEqual(batch_overlap_bound(self.plan,SPEC,self.costs,self.opt,self.scope),0.)
        self.scope.parallel=True
        self.assertEqual(batch_overlap_bound(replace(self.plan,collective=True),SPEC,
                    self.costs,self.opt,self.scope),0.)
        self.assertEqual(batch_overlap_bound(self.plan,SPEC,self.costs,
                                  dict(self.opt,disable_material=True),self.scope),0.)
        self.plan=replace(self.plan,named=True)
        self.assertFalse(self.quote()["changed"])

    def test_count_no_unresolved_reference_as_saved(self):
        self.rows[0]["each"][0]["status"]="timeout"
        self.assertFalse(self.quote()["changed"])
        self.rows[0]["each"][0]["status"]="complete"
        self.rows[0]["together"][0]["status"]="unresolved"
        self.assertFalse(self.quote()["changed"])
        self.rows[0]["together"][0]["status"]="complete"
        self.rows[0]["disagreement"]=True
        self.assertFalse(self.quote()["changed"])


class Gate(TestCase):
    def test_no_chaining_improvements_on_different_conditions(self):
        def event(key,mask,widths):
            return {(82,mask,"short",a):dict(first_width=w,adopted=4,complete=True,
                     elapsed=20 if a=="preferred" else 30) for a,w in zip(ARMS,widths)}
        rows=event(82,"0000",(1,4,4))
        rows.update(event(82,"0100",(4,1,4)))
        weights={82:["0000","0100"]}
        self.assertFalse(causes(rows,{82},weights)["attributable_to_width"])
        rows.update(event(82,"1000",(1,1,4)))
        r=causes(rows,{82},weights)
        self.assertEqual(r["attributable_positions"],1)
        self.assertFalse(r["attribution_weight"])
        rows.update(event(82,"0100",(1,1,4)))
        r=causes(rows,{82},weights)
        self.assertEqual((r["weighted_positions"],r["attributed_s"]),(1,1.))

    def test_synthetic_failures_remain_sealed(self):
        def broken(*a,**kw):
            kw["progress"].update(group=85,mask="1000",phase="long",arm="preferred")
            raise ValueError("Additional controller decision required")
        with TemporaryDirectory() as root,patch("scripts.flexed_v8_choice_gate.trials",broken):
            d=Path(root)
            with self.assertRaisesRegex(ValueError,"Additional controller"):
                evaluate_suite(d,None,[],None,"gated-development",[])
            failed=read(d/"status.json")
            self.assertFalse(failed["eligible"])
            self.assertEqual(failed["failed"]["group"],85)
            self.assertEqual(failed["digests"]["events.jsonl"],digest(d/"events.jsonl"))

    def test_no_auto_substitution_after_fallback(self):
        records=[dict(group=n,delegated=True,fallback=False,predicate=True,read="together",
                      explicit=True,proposed=4,typed_fields_complete=True,valid_start=True) for n in GROUPS]
        self.assertTrue(selected(records))
        records[0].update(delegated=False,fallback=True)
        self.assertTrue(decision(records)["eligible_for_simulation"])
        self.assertFalse(selected(records))
        proposal=dict(work=dict(coverage="all",on_read="each",on_follow="together"),action="move")
        self.assertEqual(by_arm("same-start",{},proposal),dict(work={"coverage":"all"},action="move"))
        self.assertIn("on_read",proposal["work"])

    def test_dual_polarity_and_partial_evidence(self):
        cfg=study(86)
        data=dict(blocked=False,extinguisher_present=True)
        self.assertTrue(signed_filter(cfg,{"work":{"keep_if":data}}))
        for bad in (dict(blocked=False),dict(data,blocked=True),dict(data,blocked=0)):
            self.assertFalse(signed_filter(cfg,{"work":{"keep_if":bad}}))
        self.assertRaises(ValueError,instrument,study(81),(False,)*4)
        self.assertRaises(ValueError,instrument,cfg,(True,False))
        self.assertRaises(ValueError,instrument,cfg,(1,0,1,0))


class Meter(TestCase):
    def setUp(self):
        self.job=dict(prompt="sim",data={"a":1},picture="photo",group=81)
        self.send=dict(reservation=1,limit=1,model=MODEL,reasoning_effort=EFFORT,image_sha256=["photo"])
        self.call=dict(logical_job_attempt=1,role="robot",model=MODEL,reasoning_effort=EFFORT,
                  effective_timeout_seconds=45,input=dict(a=1),image_sha256=["photo"],
                  instructions_sha256=sha256(b"sim").hexdigest(),experiment="flexed-v8-simulation",
                  dispatched_monotonic_seconds=2.,return_monotonic_seconds=3.,output={"records":[]})

    def test_all_attempts_are_irreversible(self):
        self.assertLessEqual(BEFORE+max(SCOPES.values()),LIMIT)
        self.assertEqual(BEFORE+7+4*4*14,1252)
        self.assertEqual(SCOPES["gated-development"],231)
        v=validate(self.job,[self.send],[self.call])
        self.assertTrue(v["completed"])
        self.assertEqual(v["seconds"],1.)
        for sends,calls in (([self.send],[]),([],[self.call]),([self.send],[dict(self.call,error="failure")]),
                            ([self.send],[dict(self.call,return_monotonic_seconds=47.01)])):
            row=validate(self.job,sends,calls)
            self.assertEqual((row["attempts"],row["completed"]),(1,False))
        self.assertRaises(ValueError,validate,self.job,[self.send]*2,[self.call])
        self.assertRaises(ValueError,validate,self.job,[self.send],[self.call]*2)

    def test_same_bytes_different_prompt_cost_or_profile_rejected(self):
        for f in (dict(model="different"),dict(reasoning_effort="other"),dict(input={"a":2}),
                  dict(effective_timeout_seconds=46),dict(instructions_sha256="unbound"),
                  dict(image_sha256=["stale"]),dict(return_monotonic_seconds=float("nan"))):
            self.assertRaises(ValueError,validate,self.job,[self.send],[dict(self.call,**f)])

    def test_no_incomplete_position_can_be_reissued(self):
        with TemporaryDirectory() as path:
            d=Path(path)
            plan=dict(scope="first-only",additional=7,version=VERSION,previous=BEFORE,limit=LIMIT,
                      before_digest=CLOSE_HASH,model=MODEL,effort=EFFORT,per_request=45,per_entry=1,
                      jobs=[dict(self.job,group=n) for n in GROUPS])
            write(d/"registration.json",plan)
            self.assertEqual(audit(d)[2],BEFORE)
            ep=d/"job-81"
            ep.mkdir()
            self.assertRaises(ValueError,audit,d)
            key=digest(d/"registration.json")
            write(ep/"start.json",dict(job=digest_json(self.job),registration=key))
            write(ep/"sealed.json",receipt(ep,key,self.job))
            self.assertFalse(audit(d)[1][0]["completed"])
            (d/"job-82").mkdir()
            self.assertRaises(ValueError,audit,d)


class Extension(TestCase):
    def test_fixed_cross_family_rotation_and_total(self):
        from scripts import flexed_v8_choice_protocol as launch
        jobs=list(launch.preview())
        self.assertEqual([j["n"] for j in jobs],[88,89,90,91])
        self.assertEqual(len({j["family"] for j in jobs}),4)
        self.assertEqual({tuple(sorted(j["order"])) for j in jobs},{tuple(sorted(launch.ARM))})
        self.assertEqual(len({j["order"][0] for j in jobs}),4)
        for j in jobs:
            cfg=launch.study(j["n"])
            self.assertEqual(cfg["seed"],610840+j["n"])
            ctrl=launch.controls(cfg)
            self.assertFalse(set(ctrl)&{"cohort","seed","purpose","target","order","id"})
            self.assertFalse(set(ctrl["policy"])&{"group","job","seed","id"})
            self.assertTrue(ctrl["policy"]["retain_explicit"])
            self.assertRaises(ValueError,launch.controls,dict(cfg,order=list(reversed(cfg["order"]))))
        self.assertEqual(launch.study(88)["transfer"]["condition"]["op"],"all_max")
        self.assertEqual(launch.study(90)["transfer"]["scope"],"one")

    def test_real_calls_require_a_passed_gate_not_just_files(self):
        from scripts import flexed_v8_choice_protocol as launch
        from scripts.flexed_v8_field_protocol import allow,inputs
        job=launch.study(88)
        with patch.object(launch,"authorized",return_value=False):
            self.assertRaises(ValueError,allow,job,job["order"][0])
            self.assertRaises(ValueError,inputs,job)
        self.assertRaises(ValueError,launch.confirmed_result,None,"first-only",{},[],[])
        with TemporaryDirectory() as d:
            write(Path(d)/"status.json",dict(eligible=True,digests={}))
            self.assertRaises(ValueError,launch.confirmed_result,Path(d),"gated-development",{},[],[])

    def test_no_skipping_and_no_budget_carry(self):
        from scripts import flexed_v8_choice_protocol as launch
        rows=[(n,m,"new",0) for n in launch.GROUPS for m in launch.study(n)["order"]]
        first=rows[0][:2]
        self.assertRaises(ValueError,launch.admission,1021,rows)
        self.assertRaises(RuntimeError,launch.admission,1028,rows,rows[1][:2])
        self.assertEqual(launch.admission(1028,rows,first)["required"],56)
        rows[0]=first+("active",0)
        self.assertRaises(RuntimeError,launch.admission,1028,rows,first)
        self.assertEqual(launch.admission(1028,rows,first,worker=True)["available"],224)
        rows[0]=first+("active",1)
        self.assertRaises(RuntimeError,launch.admission,1028,rows,first,worker=True)
        rows=[(n,m,"sealed",14) for n,m,s,k in rows]
        self.assertEqual(launch.admission(1028,rows)["used"],1252)
        self.assertFalse(launch.admission(1028,rows)["admitted"])
        self.assertRaises(RuntimeError,launch.admission,1028,rows,first)
