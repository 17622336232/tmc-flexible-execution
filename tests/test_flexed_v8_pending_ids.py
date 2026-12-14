"""Causal action check while the ID reader works on two older photographs."""
from dataclasses import replace
from itertools import product
from unittest import TestCase

from research.flexed_v8.detail_pair import layouts
from research.flexed_v8.pair_transit import bound
from test_flexed_v8_detail_pair import released,OPT
from test_flexed_v8_omission import missed


def explicit(order,via,plans,misses,opt):
    """Enumerate each actual repair sequence. Do not use the repair bound."""
    def hops(a,b):
        if a==b:
            return 0
        return max(1,abs(int(a[1:])-int(b[1:]))+int(b.startswith("D")))
    def walk(at,j,left):
        if j==len(plans):
            return 0
        stops=plans[j]
        used=0
        if j:
            for pos in stops:
                used+=hops(at,pos)
                at=pos
        peak=0
        for losses in range(left+1):
            for checks in product(stops,repeat=losses):
                extra=0
                pos=at
                for k in checks:
                    extra+=hops(pos,k)
                    pos=k
                peak=max(peak,extra+walk(pos,j+1,left-losses))
        return peak+used
    leg_count=1+hops(via,order[1])+walk(order[1],0,misses)
    m,p,q,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    # Include restoring the old pose before all repairs, all releases,
    # and a final H confirmation even after earlier submission consent.
    motions=leg_count*m+h
    budget=len(plans)+misses
    elapsed=leg_count*(m+c)+(len(order)-1+misses)*(p+c)+(budget+1)*(q+c)+h+4*c
    return motions,elapsed,budget


class FlightBudget(TestCase):
    def test_all_ordered_omissions_and_resource_edges(self):
        seen=0
        for bits in product((0,1),repeat=6):
            if sum(bits)<3:
                continue
            src=released([i+1 for i,b in enumerate(bits) if b])
            order=src.work()
            first,second,target=order[:3]
            ways=[target]+["S"+str(i) for i in range(int(target[1:])+1,int(second[1:]))]
            for plan in layouts(order):
                if len(plan[0])!=2:
                    continue
                for via in ways:
                    for n in range(4):
                        m,t,q=explicit(order,via,plan,n,OPT)
                        state=replace(src,at=second,remaining=t+.001,motion_left=m+.001,sends=q)
                        args=first,second,target,via,plan[1:],OPT,n
                        w=bound(state,*args)
                        self.assertTrue(w["ok"],(w,m,t,q))
                        self.assertAlmostEqual(t,w["seconds"])
                        self.assertEqual((m,q),(w["motion"],w["sends"]))
                        for alt in (replace(state,remaining=t),replace(state,motion_left=m),
                                replace(state,sends=q-1),replace(state,facts={**state.facts,"S"+target[1:]:False})):
                            self.assertFalse(bound(alt,*args)["ok"])
                        seen+=1
        self.assertGreater(seen,360)

    def test_recheck_is_not_an_extra_permission(self):
        u=replace(released(range(1,7)),at="D5",remaining=640.,sends=6,motion_left=210.)
        book=(("D4","D3"),("D2","D1"))
        def allow(state=u,via="D4",tail=book):
            return bound(state,"D6","D5","D4",via,tail,OPT,3)
        self.assertTrue(allow()["ok"])
        self.assertFalse(allow(via="S1")["ok"])
        self.assertFalse(allow(tail=())["ok"])
        self.assertFalse(allow(replace(u,age=OPT["service_bound"]))["ok"])
        self.assertFalse(allow(replace(u,shutter=False))["ok"])

    def test_advance_when_both_confirm_and_restore_on_omission(self):
        t=missed((),.055,pair_motion=True)
        self.assertTrue(t["delivered"],t)
        self.assertEqual(t["pair_steps"],[("id-leg-continued","D5","D4","D4"),
                                           ("id-leg-continued","D3","D2","D2")])
        no_signal=missed((),0.,pair_motion=True)
        self.assertFalse(no_signal["pair_steps"])
        self.assertEqual(no_signal["route"],t["route"])
        for missing in (("D6",),("D5",),("D6","D5"),("D4","D3","D2")):
            t=missed(missing,.055,pair_motion=True)
            self.assertTrue(t["delivered"],t)
            self.assertEqual(t["sent"],11+len(missing))
            self.assertEqual(t["omitted"],len(missing))
            self.assertIn("id-leg-restore",[r[0] for r in t["pair_steps"]])
            self.assertEqual(t["route"][-1],"H")
