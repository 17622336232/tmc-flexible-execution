"""Check the timing DP against independent exhaustive start constraints."""
from itertools import product
from math import inf
from unittest import TestCase

from scripts.flexed_v8_row_envelope import PHASES,service,best,barrier,schedules,explicit


def enumerate_grids(tasks,profile):
    count=sum(int(y) for x,y in tasks)
    releases=[i+1 for i,(_,v) in enumerate(tasks) if v]
    schedules=[]
    def expand(start,delivered,choices):
        if delivered==count:
            schedules.append(choices)
            return
        for width in range(1,count-delivered+1):
            first=max(start,releases[delivered+width-1])
            for boundary in range(first,len(tasks)+1):
                expand(boundary,delivered+width,choices+[(boundary,width)])
    expand(0,0,[])
    result=inf
    for schedule in schedules:
        flight=available=0.
        for t in range(len(tasks)+1):
            if t:
                flight+=tasks[t-1][0]
            for at,width in schedule:
                if at!=t:
                    continue
                duration,up=service(profile,width)
                sent=max(flight,available)
                available=sent+duration
                flight=sent+up
        result=min(result,max(flight,available))
    return result


class Arithmetic(TestCase):
    def test_one_slot_upload_and_all_available_boundaries(self):
        for profile,n in product(PHASES,range(1,5)):
            actions=tuple((v,i%2) for i,v in enumerate([5.,.2,3.1,1.,6.,.25,5.,.5][:2*n]))
            total,tape=best(actions,profile)
            self.assertAlmostEqual(enumerate_grids(actions,profile),total)
            self.assertEqual(sum(w for i,w in tape),n)
            self.assertGreaterEqual(total,sum(s for s,e in actions))
            self.assertLessEqual(total,best(actions,profile,widths=(1,))[0]+1e-8)

    def test_wait_before_return_and_full_survey_barrier(self):
        costs={}
        for src in ("H","S1","S2","S3","S4","D1","D2","D3","D4"):
            costs["warehouse","photo",src,src]=dict(layouts=4,median_s=.25)
            for dest in ("H","S1","S2","S3","S4","D1","D2","D3","D4"):
                costs["warehouse","move",src,dest]=dict(layouts=4,median_s=3.)
        r=barrier(costs,"no-window",(False,True,False,False))
        self.assertEqual(r["ideal_s"],.25+6+4*3.25+6.5+3.25+5+3.)
        self.assertEqual((r["primary"],r["secondary"]),("4","1"))
        self.assertRaises(ValueError,barrier,costs,"short",(False,)*4)
        del costs["warehouse","move","D2","H"]
        self.assertRaises(ValueError,barrier,costs,"short",(False,True,False,False))

    def test_no_noncausal_formulas(self):
        self.assertRaises(ValueError,best,[(-1.,0)],"ordinary")
        self.assertRaises(ValueError,best,[(1.,1)]*5,"ordinary")
        self.assertEqual(best([(1.,1)],"ordinary",widths=(2,))[0],inf)

    def test_indirect_trip_must_wait_for_a_receipt(self):
        route=((.2,1),(9.63,0),(.2,1))
        optimistic=best(route,"group-tail",widths=(1,))[0]
        direct_only=best(route,"group-tail",widths=(1,),indirect=(1,))[0]
        self.assertAlmostEqual(direct_only-optimistic,3.1)
        self.assertRaises(ValueError,best,route,"group-tail",indirect=(0,))

    def test_no_future_labels_in_a_fixed_policy(self):
        visits=((3.,0),(.2,1))*4
        plans=list(schedules(visits))
        self.assertEqual(len(set(plans)),126)
        for profile in PHASES:
            full=min(explicit(visits,x,profile,indirect=(2,)) for x in plans)
            self.assertAlmostEqual(full,best(visits,profile,indirect=(2,))[0])
        self.assertRaises(ValueError,explicit,visits,((2,4),),"short")
