"""A prefix is evidence, not a second service or a future answer."""
from csv import DictReader
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest import TestCase,skipUnless

from research.flexed_v8.capacity_cost import Edit,choices,evaluate,head
from research.flexed_v8.stage_pricing import Panel,pack,decide
from research.flexed_v8.release_count import estimate,fit,one_more
from scripts.flexed_v8_stage_missions import SIX
from scripts.flexed_v8_field_protocol import controls,study
from test_flexed_v8_staged import prices,program,training


def contents(name):
    with open("docs/FLEXED_V8_RECOURSE_"+name+".csv") as f:
        return list(DictReader(f))


class TestContinuation(TestCase):
    def setUp(self):
        self.plan=program()
        prior,_=fit(training())
        self.panel=Panel(controls(study(85))["timing_scope"],SIX,4,4,prices(),prior,allow_mix=True)

    def test_unseen_quantity_changes_only_the_weights(self):
        model=self.panel.forecast
        bank=one_more(model)
        self.assertEqual(len(bank),8)
        for k,m in enumerate(bank[1:]):
            self.assertEqual(m.counts,model.counts+(k,))
            self.assertAlmostEqual(sum(m.totals),1.)
            for row in product((False,True),repeat=4):
                post=list(m.tails(row))
                self.assertAlmostEqual(sum(w for _,w in post),1.)
                self.assertTrue(all(w>0 for _,w in post))
        simple=estimate(tuple(x for _,x in training()),"pooled")
        self.assertEqual(one_more(simple),(simple,))

    def test_price_includes_delivered_fronts_once(self):
        bank=(self.panel.history[1],)
        panel=replace(self.panel,history=bank)
        job=panel.job()
        here=head(job,bank[0])
        state=dict(zip(job.head,(False,True,False,True)))
        variants=tuple(choices(job,state,here.at,()))
        _,score=pack(panel,variants,state,here.at,here.shot,perf_counter()+1.,plan=self.plan)
        masses=list(panel.forecast.tails(tuple(state.values())))
        self.assertNotIn("veto",score)
        def cost(edit,suffix):
            return evaluate(job,bank[0],state,edit,dict(zip(job.tail,suffix))).now
        for v in variants:
            delta=sum(p*(cost(Edit("W"),tail)-cost(v,tail)) for tail,p in masses)
            self.assertAlmostEqual(delta,score[v.label])
        invalid=replace(panel,history=(replace(bank[0],services={}),))
        chosen,score=pack(invalid,variants,state,here.at,True,perf_counter()+1.,plan=self.plan)
        self.assertEqual(chosen,Edit("W"))
        self.assertEqual(score["veto"],"missing-or-changed-role")

    def test_independent_choice_at_current_poses_and_clocks(self):
        p=self.plan
        for row in product((False,True),repeat=4):
            state=dict(zip(p.head,row))
            options={"W":"","P":"D6"}
            if any(row):
                options["G"]=self.panel.job().due(state)[0]
            for age in (0.,6.,80.):
                def call(kind):
                    panel=replace(self.panel,mode=kind,recourse=True,ambiguity=True)
                    return decide(panel,p,state,p.tail,options,age,"S6",perf_counter()+2.)
                a,first=call("experience")
                b,second=call("generic")
                self.assertEqual(a,b)
                if age==80.:
                    self.assertEqual(a,"W")
                    self.assertNotIn("decision_gain",first)
                else:
                    for k,v in first["decision_gain"].items():
                        self.assertAlmostEqual(v,second["decision_gain"][k])

    def test_no_future_grant_inside_projection(self):
        panel=self.panel
        j=panel.job()
        state=dict.fromkeys(j.head,False)
        bits=dict.fromkeys(j.tail,True)
        for edit in (Edit("G",target="D6"),Edit("P",target="D1")):
            with self.assertRaises(ValueError):
                evaluate(j,panel.history[0],state,Edit("W"),bits,dispatch=edit)

    def test_published_failures_and_fixed_plan_costs(self):
        a,b,c=map(contents,("FIRST","BOUND","WINDOW"))
        self.assertEqual(len(a),146*4)
        self.assertEqual(sum(r["why"]=="missing-or-changed-role" for r in a),132*4)
        self.assertEqual(len(a),len(b))
        self.assertEqual(len(b),len(c))
        for x,y in zip(b,c):
            self.assertEqual(x["active"],"True")
            for k in x:
                if not k.endswith("_ms"):
                    self.assertEqual(x[k],y[k])
        data=contents("PLACEMENTS")
        self.assertEqual(len(data),170)
        self.assertTrue(all(r["same_generic"]=="True" for r in data))
        self.assertEqual({r["mask"][:4] for r in data if r["earlier"]!=r["new"]},{"1110"})
        self.assertEqual(sum(int(r["old"]) for r in contents("SUMMARY")),470)
        neg=contents("STOP")
        self.assertEqual(len(neg),6)
        self.assertTrue(all(v["halted"]==v["withdrawn"]=="1" and v["complete"]=="False"
                            and v["stale"]=="0" and v["calls"]==v["packet"] for v in neg))

    @skipUnless(Path("outputs/flexed-v8/row-cross85/flexed/digests.json").exists(),"Local image ledger")
    def test_typed_ordinary_return_and_revoke(self):
        from scripts.flexed_v8_stage_recovery import challenge
        for n in (2,3):
            r=challenge("revoked",n)
            self.assertFalse(r["complete"])
            self.assertEqual((r["withdrawn"],r["stale"],r["halted"],r["calls"]),(1,0,1,n))
            r=challenge("omit-unresolved",n)
            self.assertFalse(r["complete"])
            self.assertEqual((r["clarification"],r["handback"],r["ordinary"]),(1,1,1))
            self.assertGreater(r["unresolved"],0)
            for f in ("empty","wrong-id","duplicate","omit"):
                q=challenge(f,n)
                self.assertTrue(q["complete"])
                self.assertEqual((q["clarification"],q["calls"],q["at"]),(1,5,"H"))
