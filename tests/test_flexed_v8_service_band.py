"""Independent bounds, adverse layouts and unchanged dispatch safety."""
from copy import deepcopy
from itertools import product
from unittest import TestCase
from dataclasses import replace

from research.flexed_v8.service_band import difference,envelope
from research.flexed_v8.many_released import choose
from research.flexed_v8.referee import read
from test_flexed_v8_many_released import S,POSES,evidence


OPT=read("config/flexed_v8_pressure_07.json")["policy"]


def observations():
    return [dict(block="case%d/ctrl"%i,role="D",n=n,duration=t,status="complete",outcome=True)
            for n in (3,4) for i,t in enumerate([3.,4.,5.,7.])]


class Pricing(TestCase):
    def test_empirical_stress_has_one_vote_per_layout(self):
        rows=observations()
        v=envelope(dict(mobile=rows),OPT)
        self.assertEqual((v["low_s"],v["high_s"]),(3.75,5.75))
        w=envelope(dict(mobile=rows+[dict(rows[0],block="case0/extra")]),OPT)
        self.assertEqual((v["low_s"],v["high_s"]),(w["low_s"],w["high_s"]))
        for code in ("network_error","timeout"):
            x=envelope(dict(mobile=rows+[dict(rows[0],duration=.01,status=code,outcome=None)]),OPT)
            self.assertEqual(x["widths"],v["widths"])
            self.assertEqual((x["attempts"],x["losses"]),(9,1))
            self.assertGreater(x["stress_outage"],0.)
        for change in (dict(duration=float("nan")),dict(status="unbound"),dict(outcome=False),
                       dict(n=2),dict(n=5),dict(duration=1000.)):
            self.assertIsNone(envelope(dict(mobile=rows+[dict(rows[0],**change)]),OPT))
        self.assertIsNone(envelope(dict(mobile=rows[:-1]),OPT))

    def test_direct_upper_and_lower_costs_against_independent_empirical_extremes(self):
        # Different joint distributions. No coupling of individual calls.
        b=envelope(dict(mobile=observations()),OPT)
        clocks=[p for p in product(range(3,8),repeat=2) if b["low_s"]<=sum(p)/2<=b["high_s"]]
        for parallel,x,y in product((True,False),(0.,2.,4.,6.,9.),(0.,2.,4.,6.,9.)):
            least=min(sum(max(t,x)-(max(u,y) if parallel else u+y) for t,u in zip(old,new))/2
                      for old in clocks for new in clocks)
            self.assertLessEqual(difference(x,y,parallel,b),least+1e-9)
        fixed=envelope(dict(mobile=[dict(r,duration=5.) for r in observations()]),OPT)
        self.assertEqual(difference(9,4,True,fixed),4.)
        self.assertEqual(difference(9,4,False,fixed),0.)
        with self.assertRaises(ValueError):
            difference(9,4,True,dict(fixed,low_s=6.))

    def test_no_change_of_evidence_or_safety(self):
        history=evidence()
        history["mobile"]=observations()
        policy=dict(OPT,service_envelope=True)
        before=deepcopy(history)
        for state in (S,replace(S,remaining=250.),replace(S,sends=2),replace(S,motion_left=2.)):
            old=choose(state,"D1",POSES,history,OPT,"flexed")
            new=choose(state,"D1",POSES,history,policy,"flexed")
            self.assertEqual(new["proof"],old["proof"])
            if not old["proof"]["ok"]:
                self.assertEqual(new["selected"],"D1")
                self.assertNotIn("price",new)
            elif "service_envelope" in new.get("price",{}):
                self.assertAlmostEqual(new["price"]["old_extreme_s"],old["price"]["gain_s"])
        self.assertEqual(history,before)
class Calibration(TestCase):
    def test_all_directions_and_exits(self):
        from scripts.flexed_v8_direction_panel import patterns,STATIONS
        paths=patterns()
        self.assertEqual(len(paths),6)
        self.assertTrue(all(sorted(t)==list(STATIONS) for t in paths.values()))
        self.assertEqual(len(set((a,b) for t in paths.values() for a,b in zip(t,t[1:]))),30)
        for i in range(6):
            self.assertEqual(sorted(v[i] for v in paths.values()),list(STATIONS))

    def test_no_credit_for_prediction_alone_or_unscored_missing_leg(self):
        from scripts.flexed_v8_pricing_checks import seconds,evaluate,aggregate
        stations=("D6","D4","D3")
        edges={(x,y):dict(elapsed=3.,planned="direct",actual="direct") for x in ("S6",)+stations
               for y in stations+("H",) if x!=y}
        self.assertEqual(seconds(stations,edges,1.,6.,False),33.)
        self.assertEqual(seconds(stations,edges,1.,6.,True),25.)
        edges["D6","D4"]["actual"]="S5"
        self.assertEqual(seconds(stations,edges,1.,6.,True),29.)
        row=dict(released=stations,old="D4",nearest="D6",updated="D6",suggestion="D4")
        kept=evaluate(row,edges,1.,6.,True,False)
        self.assertEqual(kept["seconds"]["updated"],29.)
        best=evaluate(row,edges,1.,6.,True,True)
        self.assertEqual(best["seconds"]["updated"],25.)
        del edges["D3","D4"]
        bad=evaluate(row,edges,1.,6.,True,False)
        self.assertFalse(bad["complete"])
        self.assertEqual(aggregate([kept,bad])["old"]["used"],1)
class RoleClock(TestCase):
    def setUp(self):
        from test_flexed_v8_clock_support import samples
        ctx=samples(6)
        h=evidence()
        h.update(read_pairs=ctx["read_pairs"],two_released=ctx["two_released"])
        h["many_read_updates"]=[dict(group=str(i),arm="s",call=4,count=3,images=3,from_outer=True,
              continues_in_order=True,duration=[4.,6.,15.,7.][i],status="continue") for i in range(4)]
        for x in ("S6","D6","D3","D1"):
            for y in ("D6","D3","D1","H"):
                if x==y:
                    continue
                t=abs(POSES[x]["x"]-POSES[y]["x"])+2.
                h["release_routes"]["6"][x+">"+y]=dict(n=5,groups=5,failed=0,min=t,max=t)
        self.h=h
        self.state=replace(S,facts={k:k in ("S1","S3","S6") for k in S.order})
        self.opt=read("config/flexed_v8_pressure_08.json")["policy"]

    def pick(self,**opt):
        return choose(self.state,"D3",POSES,self.h,dict(self.opt,**opt),"flexed")

    def test_only_roles_supported_by_previous_return(self):
        decision=self.pick()
        v=decision["price"]
        self.assertEqual(v["groups"],[4,6])
        self.assertEqual(v["observed"],[4,6])
        self.assertEqual(v["longest_first_s"],15.)
        self.assertEqual(len(v["alternatives"]),2)
        self.assertTrue(all(r["guarded_s"]<=min(r["withdraw_s"],r["changed_next_s"])
                            for r in v["alternatives"]))
        self.assertGreater(v["gain_s"],0.)
        self.assertEqual(self.pick(ordering_extra_risk=.1)["selected"],"D3")
        for change in (dict(status="timeout"),dict(count=2),dict(from_outer=False),dict(images=4),
                       dict(continues_in_order=None),dict(status="restore")):
            r=self.h["many_read_updates"][0]
            old=dict(r)
            r.update(change)
            self.assertEqual(self.pick()["why"],"missing-stage-evidence")
            r.update(old)
        sample=self.h["many_read_updates"]
        sample.append(dict(sample[0]))
        self.assertEqual(self.pick()["selected"],"D3")

    def test_switched_next_command_still_funded(self):
        old=self.pick(three_service=False,service_envelope=False)
        q=self.pick()
        self.assertEqual(old["proof"],q["proof"])
        self.assertEqual(q["proof"]["motion"],112.)
        self.assertEqual(q["price"]["opposite_proof"]["motion"],112.)
        self.assertEqual(self.pick(cover_both_tails=False)["why"],"outside-shape")
        self.state=replace(self.state,motion_left=112.)
        for m in ("flexed","without-history"):
            r=choose(self.state,"D3",POSES,self.h,self.opt,m)
            self.assertEqual((r["why"],r["selected"]),("motion","D3"))

    def test_clock_survival_counts_a_paired_interruption(self):
        a=self.pick()["price"]
        for q in self.h["many_read_updates"]:
            q.update(continues_in_order=False)
        self.assertLess(self.pick()["price"]["gain_s"],a["gain_s"])
        self.setUp()
        self.h["read_pairs"][0].update(status="timeout",times=[5.,45.])
        self.h["two_released"][0]["duration"]=5.
        q=self.pick()["price"]
        self.assertLess(q["retained"],a["retained"])
        self.assertEqual(q["observed"][1],5)
