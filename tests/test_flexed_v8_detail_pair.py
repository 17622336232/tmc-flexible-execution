"""No grading facts enter the ID scheduler. Verify ambiguity, clocks and caps."""
from copy import deepcopy
from dataclasses import replace
from itertools import product,combinations_with_replacement
from unittest import TestCase
from research.flexed_v8.detail_pair import witness,layouts,route,bundle,select
from test_flexed_v8_survey_loop import S,POSES,SITES,OPT,HISTORY,Costs
from scripts.flexed_v8_mobile_repair_loop import episode


def released(faults):
    return replace(S,at="D"+str(max(faults)),facts={k:i in faults for i,k in enumerate(SITES,1)},
                   sends=7,motion_left=210.,remaining=620.)


def photo(k,t):
    return dict(key=k,image_id="pic"+k,sha256=k,ros_stamp=t,after=t-.1,camera_begin=t-.4,received=t+.1,
                position={j:POSES[k][j] for j in "xyz"},station=k,epoch="same",yaw=POSES[k]["yaw"])


class Check(TestCase):
    def test_two_true_fronts_must_precede_both_photos(self):
        a=photo("D2",6.)
        b=photo("D1",9.)
        scope=dict(service_poses=POSES,state_version="same",dynamic=False)
        d=dict(current_image_id=a["image_id"],scene_conditions=scope,geometry=a,
               records=[dict(object_id=k,facts=dict(cracked=k in ("S1","S2"))) for k in SITES],
               execution_clock=dict(elapsed_seconds=6.,remaining_seconds=400.),view_history=[])
        args=dict(data=d,first=a,second=b,geometry=b,order=SITES,remaining=["D2","D1"],
                  released=dict(S1=2.,S2=3.),elapsed=3.,anchor=photo("H",1.))
        saved=deepcopy(args)
        result=bundle(**args)
        self.assertEqual(args,saved)
        self.assertEqual([i["image_id"] for i in result["pending_details"]],["picD2","picD1"])
        for override in (dict(released=dict(S1=9.,S2=3.)),dict(released=dict(S1=2.)),
                     dict(released=dict(S1=float("nan"),S2=3.)),dict(second=dict(b,epoch="stale")),
                     dict(second=dict(b,image_id=a["image_id"])),dict(remaining=["D1"]),
                     dict(data=dict(d,records=d["records"][1:])),
                     dict(data=dict(d,scene_conditions=dict(scope,dynamic=True))),
                     dict(data=dict(d,records=d["records"]+[dict(object_id="S1",facts=dict(asset_id="old"))]))):
            with self.assertRaises(ValueError):
                bundle(**dict(args,**override))

    def test_all_bays_three_distinct_or_repeated_omissions(self):
        checked=0
        for mask in product((False,True),repeat=6):
            if sum(mask)<2:
                continue
            s=released([i for i,k in enumerate(mask,1) if k])
            due=route(s)
            for plan in layouts(due):
                if len(plan[0])!=2:
                    continue
                w=witness(s,plan,OPT)
                self.assertEqual(w["ok"],w["seconds"]<s.remaining and w["motion"]<s.motion_left
                                 and w["sends"]<=s.sends)
                for x in (replace(s,sends=w["sends"]-1),replace(s,motion_left=w["motion"]),
                          replace(s,remaining=w["seconds"])):
                    self.assertFalse(witness(x,plan,OPT)["ok"])
                for missed in combinations_with_replacement(due,3):
                    where=s.at
                    hops=shots=calls=0
                    for group in plan:
                        for k in group:
                            if k!=where:
                                hops+=abs(int(k[1:])-int(where[1:]))+1
                                shots+=1
                            where=k
                        calls+=1
                        for k in reversed(group):
                            for _ in range(missed.count(k)):
                                if k!=where:
                                    hops+=abs(int(k[1:])-int(where[1:]))+1
                                where=k
                                shots+=1
                                calls+=1
                    calls+=1
                    shots+=1
                    self.assertLessEqual(hops,w["legs"])
                    self.assertEqual(calls,w["sends"])
                    self.assertLessEqual(hops*9+22,w["motion"])
                    self.assertLessEqual(hops*9.25+22+shots*6.25+calls*48.25,w["seconds"])
                    checked+=1
        # Choose n of six cabinets, tile the remaining n-2 with singles
        # and pairs after the first pair, distribute three missing fields.
        from math import comb
        expected=sum(comb(6,n)*tiles*comb(n+2,3)
                     for n,tiles in zip(range(2,7),(1,1,2,3,5)))
        self.assertEqual(checked,expected)

    def test_price_uses_earlier_successful_histories_and_admissible_options(self):
        near=released([1,2])
        far=released([1,6])
        history=dict(HISTORY,released_detail_pairs=[dict(group=i,duration=5.,ok=True) for i in range(6)],
                     mobile=[dict(block=str(i)+"/common",role="D",status="complete",duration=5.2,n=3)
                             for i in range(6) for j in range(2)])
        cost=Costs(POSES,history)
        self.assertEqual(select(near,cost,OPT,"flexed")["selected"],"combine")
        self.assertEqual(select(far,cost,OPT,"flexed")["selected"],"single")
        # Three omitted fields can require three separate switches if the
        # controller asks to recheck the first, then the second, then the first.
        self.assertEqual(witness(far,(("D6","D1"),),OPT)["motion"],238)
        self.assertEqual(select(far,cost,OPT,"without-history")["selected"],"single")
        ample=replace(far,motion_left=239.)
        self.assertEqual(select(ample,cost,OPT,"without-history")["selected"],"combine")
        self.assertEqual(select(ample,cost,OPT,"flexed")["selected"],"single")
        self.assertEqual(select(near,cost,OPT,"prefetch")["selected"],"single")
        self.assertEqual(select(released([1,2,3]),cost,OPT,"flexed")["why"],"no-nonterminal-price")
        for state in (replace(near,sends=4),replace(near,at="D1"),replace(near,shutter=False),
                      replace(near,facts=dict(near.facts,S2=None)),replace(near,facts=dict(near.facts,D2="EQ-12"))):
            self.assertEqual(select(state,cost,OPT,"without-history")["selected"],"single")
        cost.feedback.extend([("D3",2.),("D4",2.)])
        self.assertEqual(select(near,cost,OPT,"flexed")["selected"],"single")
        cost.feedback.clear()
        history["released_detail_pairs"][0]["ok"]=False
        self.assertEqual(select(near,cost,OPT,"flexed")["selected"],"single")

    def test_slow_pair_and_crossover_at_fixed_permissions(self):
        old=dict(OPT,detail_latency_stress=False)
        new=dict(OPT,detail_latency_stress=True)
        now=released([1,2])
        def option(clock,travel,method,opt):
            prior=dict(HISTORY,
                released_detail_pairs=[dict(group=i,duration=t,ok=True)
                                       for i,t in enumerate((4.8,5.1,5.,6.,6.2))],
                mobile=[dict(block=str(i)+"/common",role="D",status="complete",duration=clock,n=3)
                        for i in range(6) for j in range(2)])
            costs=Costs(POSES,prior)
            costs.travel=lambda a,b:travel
            costs.shots=[.4]
            return select(now,costs,opt,method)
        # Same complete clocks and candidate. The observed slow joint answer
        # would lose the available margin over two already overlapping asks.
        a=option(5.,3.55,"flexed",old)
        b=option(5.,3.55,"flexed",new)
        self.assertEqual(a["proof"],b["proof"])
        self.assertEqual((a["selected"],b["selected"]),("combine","single"))
        self.assertLess(b["value"]["onset_stress_s"],new["margin"])
        self.assertEqual(option(5.,3.55,"without-history",new)["selected"],"combine")
        self.assertEqual(option(6.1,3.55,"flexed",new)["selected"],"combine")
        self.assertEqual(option(6.1,6.1,"flexed",new)["selected"],"single")

    def test_full_delivery_not_just_two_detections(self):
        before=episode([True]*6,3)
        after=episode([True]*6,3,details=True)
        self.assertFalse(before["delivered"])
        self.assertTrue(after["delivered"])
        self.assertEqual(after["sent"],14)
        self.assertEqual(after["omitted"],3)
        self.assertEqual(after["route"][-1],"H")
        self.assertEqual(len(after["detail_pairs"]),3)
