"""Check the limited five-front comparison against both existing event clocks.

These are counterfactual, deterministic, no-error calendars. They do not
infer permissions, forecast live service or change the candidate generator.
"""
from itertools import product
from unittest import TestCase

from research.flexed_v8.frontier_batches import forecast
from research.flexed_v8.role_timing import amount,timeline


def clocks(x,z,a,t,p):
    """Time from S1 available to all five front results, in the same units."""
    u=x+z
    single=max(a,x)+3*max(t,x)+t
    early=max(a,2*u)+max(p,2*u)+max(p,z)
    middle=max(a,x)+max(t,2*u)+max(p,u)+max(t,z)
    return single,early,middle


def compare_libraries(x,z,a,t,p):
    """The first ordinary move has no grouped reservation or spare."""
    def checked(widths,times):
        n=sum(widths)
        plan=timeline(widths,[x]*(n-1),z,{2:p},p,last_pair=p)
        ordered=amount(plan,times)
        literal=forecast(widths,[x]*(n-1),[z]*n,
                         lambda i,w:p if w==2 else times[sum(widths[:i])])
        if abs(ordered-literal["seconds"])>1.e-9:
            raise AssertionError("The two independent clocks disagree")
        return ordered
    single=sum(max(s,x) for s in (a,t,t,t))+t
    early=checked((1,2,2),(a,t,t,t,t))
    middle=max(a,x)+checked((1,2,1),(t,)*4)
    return single,early,middle


class FiveFrontTiming(TestCase):
    def test_equal_roles_with_slow_or_equal_opening(self):
        count=0
        for x,z,t,p,extra in product((1,2,4,7),(.25,.5,1,2),
                                      (1,2,3.5,4,5,6,8,9,11),
                                      (1,2,3,4,5,6,8,9,12,18,25),(0,1,5)):
            a=t+extra
            single,early,middle=clocks(x,z,a,t,p)
            self.assertEqual((single,early,middle),compare_libraries(x,z,a,t,p))
            self.assertGreaterEqual(middle,min(single,early))
            if t<=x+z or p>2*t:
                self.assertGreaterEqual(middle,single)
            else:
                self.assertGreaterEqual(middle,early)
            count+=1
        self.assertEqual(count,4752)

    def test_fast_initial_reply_can_favor_the_middle_pair(self):
        q=4.,.34,4.,4.4,4.4
        single,early,middle=compare_libraries(*q)
        self.assertAlmostEqual(single,21.60)
        self.assertAlmostEqual(early,21.76)
        self.assertAlmostEqual(middle,21.48)
        self.assertLess(middle,min(single,early))

    def test_a_mixture_is_not_an_oracle(self):
        # In each row a different schedule beats M. Before the uncertainty
        # is resolved, no single fixed alternative beats M on expectation.
        first=compare_libraries(4,1,2,2,5)
        second=compare_libraries(4,1,8,8,8)
        self.assertEqual(first,(18,25,21))
        self.assertEqual(second,(40,28,34))
        means=tuple((5*i+3*j)/8 for i,j in zip(first,second))
        self.assertEqual(means,(26.25,26.125,25.875))
        self.assertLess(means[-1],min(means[:-1]))

    def test_uncertain_pairs_even_after_an_identical_first_read(self):
        # A person deciding before dispatch cannot condition on a service
        # time that has not been observed. A and every solo price are fixed.
        low=compare_libraries(3.75,.25,8,8,4)
        high=compare_libraries(3.75,.25,8,8,26)
        self.assertEqual(low,(40,20,28))
        self.assertEqual(high,(40,60,50))
        self.assertEqual(tuple((x+y)/2 for x,y in zip(low,high)),(40,40,39))
