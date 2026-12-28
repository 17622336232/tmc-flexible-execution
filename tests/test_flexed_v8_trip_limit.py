from dataclasses import replace
from itertools import permutations
from unittest import TestCase
from scripts import flexed_v8_trip_limit as clock


def network():
    sites = ("H","S1","S2","D1","D2")
    return clock.Motion({(a,b):2. for a in sites for b in sites if a!=b},
                        {a:1. for a in sites},{})


class RouteBounds(TestCase):
    def setUp(self):
        self.m = network()
        self.t = clock.Instrument(("S1","S2"),("D1","D2"),"local",
                                  ((5.,1.),(6.,2.)),(5.,1.))

    def test_local_releases_do_not_grant_read_rights(self):
        t = replace(self.t,front=("S1",),details=("D1",),primary=((5.,1.),))
        # Opening 7, first site 3, camera 5, second camera 5, home 2.
        # Travel+shutter is hidden inside post-write time, never the upload.
        self.assertEqual(clock.on_site(t,self.m,("S1","D1")),22.)
        self.assertEqual(clock.optimistic(t,self.m,("S1","D1")),22.)
        strict = replace(t,gate="all")
        self.assertEqual(clock.on_site(strict,self.m,("S1","D1")),25.)
        self.assertEqual(clock.optimistic(strict,self.m,("S1","D1")),25.)
        self.assertRaises(ValueError,clock.on_site,t,self.m,("D1","S1"))
        self.assertRaises(ValueError,clock.on_site,t,self.m,("S1",))

    def test_first_group_never_charged_as_four_singles(self):
        job = replace(self.t,primary=((8.,2.),),details=(),gate="all")
        self.assertTrue(job.grouped)
        self.assertEqual(clock.on_site(job,self.m,job.front),7+6+8+2)
        self.assertEqual(clock.optimistic(job,self.m,job.front),7+6+8+2)

    def test_all_uploads_no_overlap_and_indirect_stops(self):
        no_overlap = replace(self.t,primary=((5.,5.),(6.,6.)),secondary=(5.,5.))
        a,b,c,_ = clock.options(no_overlap,self.m)
        self.assertEqual(a[0],7+12+21+2)
        self.assertEqual(a[0],b[0])
        self.assertEqual(b[0],c)
        self.m.splits = {("D1","D2"):.5}
        self.assertEqual(self.m.path("D1","D2",4.,True),5.)
        self.assertEqual(self.m.path("D1","D2",4.,False),6.)

    def test_earliest_finish_never_double_counts_overlap(self):
        for order in permutations(((0.,3.),(1.,5.),(10.,9.))):
            self.assertEqual(clock.finish_clock(order),19.)
        self.assertRaises(ValueError,clock.finish_clock,[(1.,-1.)])
        self.assertRaises(ValueError,replace,self.t,secondary=(1.,2.))
        self.assertRaises(ValueError,replace,self.t,details=("D1","D1"))

    def test_constrained_orders_are_an_exhaustive_subset(self):
        t = self.t
        for gate in ("all","local","independent"):
            legal=set()
            for seq in permutations(t.front+t.details):
                if seq[0]!=t.front[0]:
                    continue
                if gate=="all" and seq[:2]!=t.front:
                    continue
                if gate=="local" and seq.index("D2")<seq.index("S2"):
                    continue
                legal.add(seq)
            search = clock.feasible_orders(t.front,t.details,gate,True)
            self.assertEqual(len(search),len(legal))
            self.assertEqual(set(search),legal)
            for u in (0.,.5,2.,5.):
                test = replace(t,gate=gate,primary=((5.,u),(6.,u)))
                a,b,c,_ = clock.options(test,self.m)
                self.assertLessEqual(c,b[0])
                self.assertLessEqual(b[0],a[0])

    def test_unmeasured_and_skipped_shutter(self):
        paths = [("S1","S2","D1","H"),("S1","D1","H")]
        r = dict(legs=paths[0],observed=[["S1"],["D1"]],travel=8.,shots=3,
                 reviewed=True,complete=True,actual_requests=0,thin=0,missing=0,
                 wait=16.,overlap=0,cpu_ms=0,cpu_hidden_ms=0,elapsed=27.,calls=3,
                 clock_receipts=[(["S1"],5.,1.,0),(["D1"],5.,1.,0)])
        self.assertEqual(clock.validate_visit(r,self.m,{},True),(0,1))
        self.assertRaises(ValueError,clock.validate_visit,r,self.m,{},False)
        self.assertRaises(ValueError,clock.validate_visit,dict(r,elapsed=24.),self.m,{},True)
