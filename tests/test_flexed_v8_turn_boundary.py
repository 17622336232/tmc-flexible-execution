"""Race at the end of a real controller step, using local deterministic events."""
from unittest import TestCase
from scripts.flexed_v8_turn_boundary import check,STOPS
from test_flexed_v8_return_join import history


class Turn(TestCase):
    def test_revisit_cannot_be_counted_as_an_early_exposure(self):
        from research.flexed_v8.mobile_referee import arrival_exposure
        flight=[(1.,2.,"move","S4"),(2.5,3.5,"move","D2"),(4.,5.,"move","S4")]
        late=dict(revisit=("S4",5.01,5.1))
        self.assertIsNone(arrival_exposure(flight,late,flight[0],"S4",bounded=True))
        self.assertEqual(arrival_exposure(flight,late,flight[0],"S4",bounded=False),"revisit")
        early=dict(early=("S4",2.1,2.2),**late)
        self.assertEqual(arrival_exposure(flight,early,flight[0],"S4",bounded=True),"early")

    def test_interrupt_during_hop_or_unfinished_frame(self):
        for moment in ("move-S4","photo-S4"):
            a=check(history(),moment,"ordinary",strict=False)
            self.assertTrue(a["violation"])
            self.assertTrue(a["postponed"])
            b=check(history(),moment,"ordinary",fix=True)
            self.assertTrue(b["complete"])
            self.assertFalse(b["violation"])
            self.assertFalse(b["postponed"])
            self.assertEqual(b["read_first"],"D2")
            self.assertEqual(b["recovery_verified"],{4:int(moment=="photo-S4")})
            self.assertFalse(b["late_before_first"])

    def test_urgent_always_comes_first(self):
        for stop in STOPS:
            b=check(history(),stop,"urgent",fix=True)
            self.assertTrue(b["complete"])
            self.assertFalse(b["violation"])
            self.assertEqual(b["read_first"],"D2")
            self.assertEqual(b["questions"],[["S1","S2","S3"],["D2"],["S4","S5","S6"],["D5"]])
            self.assertEqual(b["calls"],6)
            self.assertEqual(len(b["rejected"]),12)
            self.assertFalse(b["late_before_first"])

    def test_common_recovery_in_both_arms(self):
        for i,j in ((1,4),(2,6),(3,5)):
            a=check(history(),"move-S5","ordinary",fix=True,first=i,later=j)
            b=check(history(),"move-S5","ordinary",fix=True,no_defer=True,first=i,later=j)
            c=check(history(),"held-first","ordinary",fix=True,first=i,later=j)
            self.assertFalse(c["evidence_before"])
            self.assertEqual(c["order"][:4],["S1","S2","S3","D"+str(i)])
            self.assertTrue(a["postponed"])
            self.assertFalse(b["postponed"] or c["postponed"])
            self.assertEqual(b["recovery_verified"],{4:1})
            self.assertEqual(c["recovery_verified"],{4:0})
            self.assertEqual(a["questions"][1],b["questions"][2])
            self.assertTrue(all(v["complete"] and v["fields"]==8 and not v["violation"]
                           for v in (a,b,c)))
            self.assertEqual([v["calls"] for v in (b,c)],[6,6])
            if i==3 and j==5:
                # The fixed grouping control can also legally merge two
                # ID readings, but only with both positive returns in hand.
                self.assertEqual((a["calls"],a["questions"][-1]),(5,["D5","D3"]))
            else:
                self.assertEqual(a["calls"],6)

    def test_withdraw_does_not_pause_or_defer(self):
        for t in ("no-leg","move-S4","move-S6"):
            b=check(history(),t,"withdraw",fix=True)
            self.assertFalse(b["recovery_verified"])
            self.assertFalse(b["postponed"])
            self.assertEqual(b["read_first"],"D2")

    def test_rejoin_cannot_override_the_new_id_answer(self):
        def revoke(actor,data,reply):
            if actor.calls==3:
                reply["work"]=dict(actor.scope,on_owed="cancel")
        def urgent(actor,data,reply):
            if actor.calls==3:
                reply["action"]["immediate"]=True
        def different(actor,data,reply):
            if actor.calls==3:
                reply["action"]["goal"]="S5"
        for handler in (revoke,urgent,different):
            q=check(history(),"move-S6","urgent",fix=True,alter=handler)
            self.assertFalse(q["recovery_verified"])
            self.assertTrue(any(x["event"]=="sweep-rejoin-denied" for x in q["events"]))
