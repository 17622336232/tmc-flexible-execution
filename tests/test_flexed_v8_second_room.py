"""Cross-check the optimistic resource calendar by explicit event ordering."""
from itertools import permutations
from unittest import TestCase

from scripts.flexed_v8_second_room import lower


class LowerBound(TestCase):
    def test_one_slot_precedence_and_home(self):
        def flight(a,b):
            return 0 if a==b else 4 if b=="H" else 3
        for ready,answer in (((),5+6+5+4),(("a",),6+5+4),(("a","b"),10+4)):
            self.assertEqual(lower("start",("a","b"),ready,flight,lambda _:2.,5.,1.),answer)
        self.assertEqual(lower("start",(),(),flight,lambda _:2.,5.,1.),4.)
        with self.assertRaises(ValueError):
            lower("start",(),(),flight,lambda _:2.,5.,6.)

    def test_compare_explicit_small_event_chains(self):
        flight=lambda a,b:0. if a==b else float(1+(int(a)*5+int(b if b!="H" else 0)*3)%7)
        capture=lambda x:1. if x=="1" else 1.3
        # Split every leg/shutter and enumerate the complete precedence graph.
        for count in range(4):
            sites=set("123")
            ready=set(sorted(sites)[:count])
            for read,upload in ((3.,3.),(4.,1.),(12.,2.)):
                best=1e6
                for order in permutations(sorted(sites-ready)):
                    actions=[(action,k) for k in order for action in ("fly","shot")]
                    # Each single service consumes one ready source. Their
                    # identities are irrelevant only with equal durations.
                    def traverse(j,stock,pose,t,free):
                        if j==len(actions) and not stock:
                            return max(t,free)+flight(pose,"H")
                        prices=[]
                        if stock:
                            when=max(t,free)
                            prices.append(traverse(j,stock-1,pose,when+upload,when+read))
                        if j<len(actions):
                            kind,k=actions[j]
                            if kind=="fly":
                                prices.append(traverse(j+1,stock,k,t+flight(pose,k),free))
                            else:
                                prices.append(traverse(j+1,stock+1,k,t+capture(k),free))
                        return min(prices)
                    best=min(best,traverse(0,count,"0",0.,0.))
                self.assertAlmostEqual(best,lower("0",sites,ready,flight,capture,read,upload))
