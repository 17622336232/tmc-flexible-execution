import unittest
from dataclasses import replace
from time import perf_counter
from research.flexed_v8.experience import Sample, Price, choose, survival, empirical
from research.flexed_v8.proof import Load, Segment, Limits, certify, common_prefix
from research.flexed_v8.schedule import (Camera, camera_proof, Route, Scenario, itinerary,
                                         route_options, metrics, prefixes)
from research.flexed_v8.oracle import enumerate_suffix,revelation_game


class Feasibility(unittest.TestCase):
    def test_camera(self):
        c=Camera()
        self.assertEqual(camera_proof(c,(),joint=False).bound,14)
        self.assertFalse(camera_proof(c,()).admitted)
        self.assertEqual(camera_proof(c,()).bound,18)
        self.assertTrue(camera_proof(c,(0,)).admitted)
        self.assertEqual(camera_proof(c,(0,)).bound,14)
        self.assertFalse(camera_proof(replace(c,deadline=14,setup=.01),(0,)).admitted)
        self.assertFalse(camera_proof(replace(c,early=()),(0,)).admitted)
        self.assertFalse(camera_proof(replace(c,max_sends=1),(0,)).admitted)
        self.assertFalse(camera_proof(replace(c,max_energy=12,hold=.1),(0,)).admitted)

    def test_exact(self):
        for c in (Camera(),Camera(uncertain=True,repair=1,max_sends=4),
                  Camera(exclusive=True),Camera(early=()),Camera(jobs=3,early=(0,1,2),max_sends=3)):
            for pre in prefixes(c):
                self.assertEqual(camera_proof(c,pre).admitted,enumerate_suffix(c,pre)<=c.deadline)

    def test_reveal(self):
        self.assertFalse(revelation_game()["feasible"])
        self.assertTrue(revelation_game()["per_branch"])
        self.assertFalse(common_prefix([([(5,0)],[(0,"A")]),([(5,1)],[(0,"B")])]))
        self.assertTrue(common_prefix([([(5,0)],[(5,"A")]),([(5,1)],[(5,"B")])]))

    def test_splitting(self):
        first=Segment("issue",("x",),{(True,):Load(6),(False,):Load(0)})
        other=Segment("revisit",("x",),{(True,):Load(0),(False,):Load(5)})
        def solve(key="x",**kw):
            return certify((first,replace(other,keys=(key,))),{k:(False,True) for k in "xy"},
                           {"x":0,"y":0},Limits(7),**kw)
        self.assertFalse(solve(depth=0).admitted)
        self.assertEqual(solve(depth=0).bound,11)
        self.assertTrue(solve().admitted)
        self.assertEqual(solve().bound,6)
        self.assertFalse(solve("y").admitted)
        self.assertFalse(solve(until=perf_counter()-1).admitted)

    def test_energy_wait_and_expiry(self):
        one=Segment("read",("x",),{(False,):Load(1,1),(True,):Load(3,2)})
        domain={"x":(False,True)}
        self.assertFalse(certify((one,),domain,{"x":4},Limits(8,6,hover=1),depth=0).admitted)
        self.assertTrue(certify((one,),domain,{"x":4},Limits(8,6,hover=1)).admitted)
        self.assertFalse(certify((one,),domain,{"x":4},Limits(8,5,hover=1)).admitted)
        self.assertTrue(certify((one,),domain,{"x":4},Limits(8,7,hover=1)).admitted)
        self.assertFalse(certify((one,),domain,{},Limits(8)).admitted)
        self.assertFalse(certify((replace(one,exit="other"),),domain,{"x":0},Limits(5)).admitted)
        late=Segment("photo",(),{():Load(2,expires=1,consume_at=1)},release=1)
        self.assertFalse(certify((late,),{},{},Limits(8)).admitted)

    def test_appendix(self):
        for t in (5,10):
            m=max(7,t)
            for x,r,expected in (("negative","",[t+6,t+1,m+1]),
                                 ("positive","",[t+8,t+10,max(t+1,7)+1]),
                                 ("unknown","negative",[t+8,t+10,m+10]),
                                 ("unknown","positive",[t+10,t+12,m+10])):
                self.assertEqual([itinerary(k,Scenario(t,x,r)).cost for k in "WGP"],expected)
        self.assertFalse(route_options(route=Route(horizon=21))["G"]["admitted"])
        self.assertFalse(route_options(route=Route(allow_early=False))["P"]["admitted"])
        self.assertTrue(route_options(route=Route(retained_tag=True))["reuse"]["admitted"])
        self.assertTrue(itinerary("G",Scenario(5,"missing","unknown")).fail)
        self.assertFalse(route_options(route=Route(lifetime=.1))["P"]["admitted"])

    def test_intervals(self):
        m=metrics([(0,5,"model"),(2,6,"model"),(1,4,"move"),(3,4,"photo")])
        self.assertEqual((m["wait_s"],m["overlap_s"],m["calls"]),(3,3,2))


class Risk(unittest.TestCase):
    def test_tail(self):
        pos=Sample("a","a",6,("pos",))
        neg=Sample("b","b",3,("neg",))
        late=Sample("c","b",20,("pos",),completed=10)
        cens=Sample("d","a",2,(),"censored")
        ok,unknown=survival([pos,neg,pos,cens,late],3,cutoff=10)
        self.assertEqual(ok,[pos])
        self.assertEqual(unknown,[cens])
        self.assertEqual(empirical(ok,3,2),{})
        self.assertEqual(empirical(ok,3,3),{("pos",):1})
        self.assertIsNone(empirical([],3,3))

    def test_bound(self):
        scenes={"slow":[Sample("0","g",4,())],"fast":[Sample("1","g",1,())]}
        def costs(m,s):
            return {"baseline":Price(5,8),"short":Price(2,3),"risky":Price(1,1,0,.3),
                    "lucky":Price(.5,s.duration+2),"missing":Price.unknown(30)}[m]
        result=choose("baseline",["short","risky","missing","lucky"],scenes,costs)
        self.assertEqual(result["selected"],"short")
        self.assertEqual(result["scores"]["short"]["gain_s"],2.)
        self.assertEqual(choose("baseline",["short"],{},costs)["selected"],"baseline")
