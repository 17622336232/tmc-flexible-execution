"""A query cannot obtain its own permission. New camera shapes need their own clocks."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase,skipUnless
from unittest.mock import patch

from research.flexed_v8 import mixed_work as m
from research.flexed_v8.conditional_choice import role
from research.flexed_v8.dual_sensor import PairLedger
from research.flexed_v8.experience import Price
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.mixed_price import Use,Comparison,evaluate,quote
from research.flexed_v8.paired_choice import Plan,Window
from scripts.flexed_v8_live_slots import controls,study


def case(n=85):
    cfg=controls(study(n))
    schema=cfg["inspection"]
    paired=getattr(schema,"pair_sources",False)
    p=Plan(("S1","S2","S3","S4"),("D4","D3","D2","D1"),False,False,True,True,True,
           bool(getattr(schema,"single_target",False)),(),"e",collective=schema.collective,
           gated=not paired,follow_implicit=True,width_implicit=True)
    b=(PairLedger if paired else Ledger)(p.order,p.epoch,schema=schema)
    return p,b,cfg["timing_scope"]


def accept(book,k,value):
    token="img"+k
    row=dict(object_id=k,facts={book.schema.name(k):value},evidence_image_id=token)
    accepted=book.accept(dict(records=[row]),{token:dict(sha256="abc",key=k,epoch="e",
                             camera_begin=1.,received=2.)},3.)
    if accepted!=[k]:
        raise AssertionError("Unaccepted receipt")


class Discovery(TestCase):
    def test_release_is_prior_to_both_exposure_and_read(self):
        p,b,s=case()
        self.assertFalse(m.discover(p,b,s,"S1",False,remaining=True))
        accept(b,"S1",True)
        g=m.discover(p,b,s,"S2",True,remaining=True)
        self.assertIn(("S2","S3","S4","D1"),g)
        self.assertIn(("S2","S3","S4"),g)
        self.assertTrue(all(not set(x)&{"D2","D3","D4","S1"} for x in g))
        self.assertNotIn(("S2","S3","S4"),m.discover(p,b,s,"S2",True))
        self.assertFalse(m.discover(p,b,s,"S2",False))
        self.assertIn(("D1","S2","S3","S4"),m.discover(p,b,s,"D1",False))
        b.released.clear()
        self.assertFalse(m.discover(p,b,s,"S2",True))

    def test_no_duty_is_lost_in_any_outcome(self):
        p,b,s=case()
        accept(b,"S1",True)
        f=b.facts
        for g in m.discover(p,b,s,"S2",True,remaining=True):
            alt=m.group_plan(p,f,True,g)
            for w in p.active_bits(f):
                original=p.route(f,w,True)
                changed=alt.route(f,w,True)
                self.assertTrue(m.changes(p,f,True,g,[original],[changed],False))
                self.assertEqual(changed[0],g)
                self.assertCountEqual(sum(original,()),sum(changed,()))
            stale=dict(f,S2=False)
            self.assertEqual(alt.next(stale,True),p.next(stale,True))
        self.assertEqual(role(p,b.schema,("S2","D1")),("mixed",("cracked","asset_id")))

    def test_omitted_preferences_cannot_override_a_ban(self):
        p,b,s=case()
        accept(b,"S1",True)
        for q in (replace(p,width_implicit=False),replace(p,batch=True),replace(p,delay=False),
                  replace(p,follow_implicit=False),replace(p,epoch="new"),replace(p,priority="S2")):
            self.assertFalse(m.discover(q,b,s,"S2",True,remaining=True))
        for key in ("defer","combine","independent_follow"):
            self.assertFalse(m.discover(p,b,replace(s,**{key:False}),"S2",True))
        b.conflict.add("S1")
        self.assertFalse(m.discover(p,b,s,"S2",True))

    def test_negative_primary_means_only_unconditional_work(self):
        p,b,s=case()
        accept(b,"S1",False)
        self.assertFalse(m.discover(p,b,s,"S2",True))
        self.assertEqual(m.discover(p,b,s,"S2",True,remaining=True),(("S2","S3"),("S2","S3","S4")))
        p,b,s=case(81)
        accept(b,"S1",1)
        self.assertFalse(m.discover(p,b,s,"S2",True,remaining=True))

    def test_pair_and_single_target_are_independent_grants(self):
        for n in (84,86):
            p,b,s=case(n)
            self.assertEqual(m.discover(p,b,s,"S1",False,remaining=True),(("S1","D1"),))
            self.assertFalse(m.discover(replace(p,gated=True),b,s,"S1",False))
            g=("S1","D1")
            self.assertFalse(m.changes(p,{},False,g,[(("S1",),)],[ (g,) ],False))
            self.assertTrue(m.changes(p,{},False,g,[(("S1",),)],[ (g,) ],True))

    def test_camera_used_by_the_incumbent_is_part_of_the_price(self):
        p,b,s=case(83)
        accept(b,"S1",2)
        robot=NS(dual_reader=True,typed_camera=True,scalar_camera=False,scalar_shapes=(),camera_order=(),
                 timing_scope=s,flight=NS(goals={"S1":[0,0]}))
        work=NS(robot=robot,loop=NS(held=None,method="flexed",options={}),book=b,delayed=True)
        key=lambda:m.execution_key(work,p,("S2","D1"))
        original=key()
        robot.scalar_camera=True
        self.assertNotEqual(key(),original)
        robot.scalar_camera=False
        work.loop.held=("frame",)
        self.assertNotEqual(key(),original)
        work.loop.held=None
        work.loop.options["required_transit"]=True
        self.assertNotEqual(key(),original)


def evidence(contract):
    return [Comparison(contract,str(i),Price(25.,25.),Price(16.,17.),True,True,
             Use(12.,4),Use(13.,2),i+1.) for i in range(4)]


class Prices(TestCase):
    def setUp(self):
        self.rows=evidence(("typed",))
        self.opt=controls(study(85))["policy"]

    def choose(self,first=None,limits=(121.5,88.,6,True),cutoff=6.):
        rows=self.rows if first is None else [first]+self.rows[1:]
        return evaluate(rows,("typed",),limits,self.opt,cutoff)["selected"]

    def test_suffix_support_applies_to_larger_real_budgets_only(self):
        self.assertEqual(self.choose(),"join")
        self.assertEqual(self.choose(limits=(87.431,17.,4,False)),"join")
        for limits in ((24.99,24.,4,True),(50.,12.99,4,True),(50.,20.,3,True)):
            self.assertEqual(self.choose(limits=limits),"keep")
        self.assertEqual(self.choose(replace(self.rows[0],joint_usage=Use(10.,2,True)),
                                     (50.,15.,5,False)),"keep")

    def test_censoring_risk_and_causal_cutoff(self):
        for update in (dict(source_match=False),dict(verified=False),dict(contract=("four-S",)),
                       dict(joint=Price.unknown(10.)),dict(joint=Price(1.,1.,1.,1.)),
                       dict(verified=1),dict(layout="1"),dict(sealed_at=6.),dict(sealed_at=float("nan"))):
            self.assertEqual(self.choose(replace(self.rows[0],**update)),"keep")
        self.assertEqual(self.choose(cutoff=4.),"keep")

    def test_no_bad_panel_can_disappear(self):
        work=NS(frame=lambda:Window("S2",106.,63.,8,False),loop=NS(options=self.opt),
                robot=NS(costs=NS(prior=dict(mixed_cutoff=6.,mixed_suffix=self.rows))))
        group=("S2","D1")
        options={group:(None,None,("typed",))}
        self.assertEqual(quote(work,options)[0],group)
        self.rows.append({})
        self.assertEqual(quote(work,options)[0],())


@skipUnless(Path("outputs/flexed-v8/row-cross85/flexed/digests.json").exists(),"sealed programs local only")
class Interpreter(TestCase):
    def test_real_interpreter_needs_a_matching_earlier_panel(self):
        from scripts.flexed_v8_bundle_control import one,plans
        p=plans()[85]
        g=("S2","S3","S4","D1")
        opts={}
        chose=m.select
        def remember(w,choices):
            if g in choices:
                opts["signature"]=choices[g][2]
            return chose(w,choices)
        with patch.object(m,"select",remember):
            base=one(p,"1000","","ordinary","automatic")
        self.assertFalse(base["packed"])
        history=p[0][1]
        h=dict(history,mixed_cutoff=8.,mixed_suffix=evidence(opts["signature"]))
        joined=((p[0][0],h,*p[0][2:]),*p[1:])
        a=one(joined,"1000","","ordinary","automatic")
        self.assertEqual(a["packets"],[list(g)])
        self.assertTrue(a["complete"] and a["reviewed"] and a["supported"]==1)
        self.assertEqual(a["calls"],base["calls"]-3)
        self.assertFalse(one(joined,"0100","","ordinary","automatic")["supported"])

    def test_first_pair_is_really_asked_and_final_membership_changes(self):
        from scripts.flexed_v8_bundle_control import one,plans
        p=plans()[86]
        rows=[one(p,"0010",other,"ordinary","local") for other in ("0100","0110")]
        self.assertEqual([v["reported"] for v in rows],[0,1])
        self.assertEqual(rows[0]["observed"],rows[1]["observed"])
        self.assertEqual(rows[0]["observed"][0],["S1","D1"])
        self.assertTrue(all(v["packed"]==4 for v in rows))
