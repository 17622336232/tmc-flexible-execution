"""Independent small policies and negative cases, without service requests."""
from csv import DictReader
from dataclasses import replace
from itertools import permutations,product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase
from research.flexed_v8.paired_choice import Window,Plan
from research.flexed_v8.panel_timing import difference
from research.flexed_v8.program_evidence import Slot,Incomparable
from research.flexed_v8.last_primary import confirmed,programs,priced
from scripts.flexed_v8_tail_exchange import substitute,parts


class WindowTest(TestCase):
    def setUp(self):
        self.p=Plan(("S1","S2","S3","S4"),("D1","D2","D3","D4"),False,False,True,True,
                    True,False,(("blocked",False),),"epoch",follow_implicit=True)
        goals={k:dict(x=i,y=0,z=2) for i,k in enumerate(self.p.order+self.p.follow+("H",))}
        opt=dict(move_bound=9,photo_bound=6,service_bound=48,check_bound=.25,
                 home_bound=22,require_write=True,compute_ms=40)
        self.cal=NS(options=opt,costs=NS(goals=goals),frame=NS(at="S1"),shot=.5,
                    move=lambda a,b:4 if a!=b else 0)
        self.frame=Window("S1",720,240,13)
        self.cap=NS(parallel=True,defer=True)
        self.forecast=dict(values=(True,True,False,True),duration=[5.,4.,3.,6.],
               write_s=[1.,1.,1.,2.],scope="instrument",status="complete",
               observations=[dict(scope="instrument") for _ in range(4)])

    def test_same_decision_on_both_answers(self):
        for seq in permutations(self.p.follow):
            p=replace(self.p,follow=seq)
            for bits in product((True,False),repeat=3):
                f=dict(zip(p.order,bits))
                a=next((k for k in seq if bits[int(k[1])-1:int(k[1])]==(True,)),None)
                b=next(k for k in seq if (bits+(True,))[int(k[1])-1])
                self.assertEqual(confirmed(p,f),a if a==b else None)
                self.assertIsNone(confirmed(replace(p,collective=True),f))

    def test_reserve_and_age(self):
        rule,report=programs(self.p,self.p,self.frame,self.cal,self.cap,float("inf"))
        self.assertEqual(report["covered"],7)
        self.assertEqual(rule[(False,False,True)].destination,"D3")
        for status in ("timeout","unresolved"):
            h=dict(self.forecast,status=status)
            self.assertIs(priced(h,rule,self.p,None,self.cal.options),h)
        for t in (False,True):
            x=dict(self.forecast,values=(True,True,False,t))
            actual=priced(x,rule,self.p,None,self.cal.options)
            self.assertEqual(actual["last_forward_s"],4)
            self.assertNotIn("last_forward_s",x)
            y=dict(duration=[9.])
            before=difference(x,y,(4.,)*3,1.,.02)[0]
            self.assertLess(difference(actual,y,(4.,)*3,1.,.02)[0],before)
            with self.assertRaises(ValueError):
                difference(dict(actual,last_forward_s=4.01),y,(4.,)*3,1.,0.)
        x=dict(self.forecast,values=(True,True,True,False))
        self.assertNotIn("last_forward_s",priced(x,rule,self.p,None,self.cal.options))

    def test_no_authority_or_budget(self):
        for f in (replace(self.frame,seconds=75),replace(self.frame,sends=4),replace(self.frame,motion=5)):
            self.assertFalse(programs(self.p,self.p,f,self.cal,self.cap,float("inf"))[0])
        for p in (replace(self.p,advance=False),replace(self.p,delay=False),replace(self.p,named=True)):
            self.assertFalse(programs(p,p,self.frame,self.cal,self.cap,float("inf"))[0])
        self.cap.parallel=False
        self.assertFalse(programs(self.p,self.p,self.frame,self.cal,self.cap,float("inf"))[0])

    def test_changed_home_must_be_charged(self):
        other=replace(self.p,follow=self.p.follow[::-1])
        self.cal.move=lambda a,b:9 if b=="H" and a=="D4" else 4
        rule,_=programs(self.p,other,self.frame,self.cal,self.cap,float("inf"))
        go=rule[False,False,True]
        self.assertEqual(go.extra,5.)
        self.assertEqual(go.advantage(6.,1.),0.)
        with self.assertRaises(TimeoutError):
            programs(self.p,other,self.frame,self.cal,self.cap,0.)

    def test_no_double_count_or_early_move(self):
        front=Slot(("S1",),4.,5.,9.,9.1,.2)
        detail=Slot(("D1",),11.,12.,17.,17.1,.4)
        actions=[(0.,1.),(5.1,8.),(12.,18.)]
        ledger=parts((front,detail),actions)
        self.assertAlmostEqual(ledger["overlap_s"],7.9)
        self.assertAlmostEqual(ledger["subtotal_s"],13.6)
        with self.assertRaises(Incomparable):
            parts((front,detail),[(4.99,6.)])
        changed=replace(detail,sent=14.)
        self.assertEqual(substitute((front,detail),(changed,)),[front,changed])
        with self.assertRaises(KeyError):
            substitute((front,detail),(replace(detail,views=("D2",)),))

    def test_ledger(self):
        def rows(name):
            with (Path(__file__).resolve().parents[1]/"docs"/("FLEXED_V8_"+name+".csv")).open() as f:
                return list(DictReader(f))
        a,b,c=map(rows,("TAIL_SUPPORT","TAIL_ACTIONS","LAST_PRICE"))
        self.assertEqual((len(a),len(b),len(c)),(56,84,248))
        self.assertEqual(sum(v["status"]=="supported" for v in a),27)
        self.assertEqual(sum(v["withheld"]=="True" for v in b),6)
        for v in c:
            if v["gain"]:
                self.assertLessEqual(float(v["gain"]),float(v["old_gain"])+.000002)
            self.assertEqual(v["changed"],"False")
