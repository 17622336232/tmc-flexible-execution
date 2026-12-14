"""Exercise real controller hooks using local deterministic test data only."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8.detail_pair import witness,select,DetailContinuation,live_support
from research.flexed_v8.detail_route import cover
from research.flexed_v8.frontier_batches import resumed,catalogue
from research.flexed_v8.mobile import State,Costs
from research.flexed_v8.referee import read
from scripts.flexed_v8_detail_route_lab import exercise
from scripts.flexed_v8_mobile_prior import settled_turn
from scripts.flexed_v8_turn_boundary import check
from test_flexed_v8_return_join import history
from test_flexed_v8_survey_loop import POSES,SITES

OPT=read("config/flexed_v8_mobile_19.json")["policy"]


class Integrated(TestCase):
    def test_same_pair_both_legs_and_denial_with_real_return(self):
        h=history()
        for position in (1,3):
            for case in ("live","no-grant","immediate","cancel-order","cancel-owed",
                         "cancel-pair","revoke-order","revoke-owed","revoke-pair"):
                q=exercise(h,OPT,case,first=position)
                self.assertTrue(q["complete"] and not q["violation"],q)
                self.assertEqual(q["paired"],case=="live" or case.startswith("revoke-"))
                if case.startswith("revoke-"):
                    self.assertEqual(q["after_withdrawal"],"D%d"%position)
                    self.assertIn("fresh",q["actions"])
                if q["paired"] and position==1:
                    self.assertEqual(len(q["rejected"]),7)
        q=exercise(h,OPT,"second-denied")
        self.assertTrue(q["complete"] and not q["paired"])
        self.assertEqual(q["paths"],[dict(step=4,via="S2",restored=True)])
        self.assertEqual(q["questions"][-2:],[["D4"],["D1"]])
        self.assertEqual(q["blocked"],["S2"])
        self.assertEqual(len(q["rejected"]),7)
        far=exercise(h,OPT,"live",first=1,last=6)
        self.assertFalse(far["paired"])

    def test_one_pair_one_permission(self):
        h=history()
        for i in (1,3):
            observed=exercise(h,OPT,"single-record",first=i)
            self.assertTrue(observed["complete"])
            self.assertEqual(sum(k["event"]=="detail-repair" for k in observed["events"]),1)
            later=exercise(h,OPT,"both-missing",first=i)
            self.assertTrue(later["complete"])
            self.assertEqual(later["seen"][later["actions"].index("second-record")+1],"D"+str(i))
            self.assertIn("fresh",later["actions"])
            self.assertNotIn("detail-repair",[k["event"] for k in later["events"]])

    def test_joint_refusal_instead_of_unfunded_return(self):
        s=State(SITES,{k:k in ("S1","S4") for k in SITES},"D4",0.,444.,5,3,167.)
        self.assertTrue(witness(s,(("D4","D1"),),OPT)["ok"])
        self.assertEqual(cover(s,"S2",OPT)["why"],"requests")
        p=replace(s,sends=6)
        q=cover(p,"S2",OPT)
        self.assertTrue(q["ok"])
        self.assertEqual((q["seconds"],q["motion"],q["sends"]),(443.,166.,6))
        for st in (replace(p,remaining=q["seconds"]),replace(p,motion_left=q["motion"]),
                   replace(p,facts=dict(p.facts,S4=False)),replace(p,age=.1),
                   replace(p,remaining=float("nan"))):
            self.assertFalse(cover(st,"S2",OPT)["ok"])
        self.assertFalse(cover(p,"S5",OPT)["ok"])

    def test_the_via_caps_first_question_overlap(self):
        s=State(SITES,{k:k in ("S1","S4") for k in SITES},"D4",0.,520.,9,3,220.)
        h=history()
        h.update(released_detail_pairs=[dict(group=i,duration=6.,ok=True) for i in range(6)],
             mobile=[dict(block=str(i)+"/common",role="D",n=3,status="complete",duration=5.5)
                     for i in range(6) for _ in range(2)])
        c=Costs(POSES,h)
        c.travel=lambda a,b:3.2 if b=="S2" else 9.
        c.shots=[.4]
        before=select(s,c,OPT,"flexed")
        after=select(s,c,OPT,"flexed",via="S2")
        self.assertEqual((before["selected"],after["selected"]),("single","combine"))
        self.assertEqual(after["proof"],before["proof"])
        self.assertAlmostEqual(after["value"]["body_s"],3.2)
        self.assertFalse(after["value"]["includes_shutter"])
        self.assertTrue(before["value"]["includes_shutter"])

    def test_survey_resumptions_bill_the_actual_photos(self):
        s=State(SITES,dict(S1=True,S2=False,S3=False,D1="read"),"S4",0,640.,9,3,179.)
        old,=[q for q in catalogue(s,OPT) if list(map(len,q["packets"]))==[3]]
        for n,res,delta in ((0,[],6.25),(1,[],0.),(1,["S4"],-6.25),(2,["S4","S5"],-27.75)):
            p,=resumed(s,OPT,SITES[3:],n,res)
            self.assertAlmostEqual(p["seconds"],old["seconds"]+delta)
            self.assertEqual(p["motion"],old["motion"]-9*int(n==2))
            self.assertFalse(resumed(replace(s,remaining=p["seconds"]),OPT,SITES[3:],n,res))
        for n,res in ((0,["S4"]),(1,["S5"]),(2,["S5"]),(2,["S4"]),(3,[])):
            self.assertFalse(resumed(s,OPT,SITES[3:],n,res))
        for stop,n in (("held-first",0),("move-S5",1),("move-S6",2)):
            r=check(history(),stop,"urgent",fix=True,reprice=True)
            self.assertTrue(r["complete"] and not r["violation"])
            self.assertEqual(r["recovery_verified"],{4:n})
            self.assertEqual(len(r["rejected"]),12)

    def test_no_foreknowledge_of_returned_classification(self):
        row=dict(facts=dict(cracked=True),object_id="S6",evidence_image_id="first")
        q=dict(input=dict(geometry=dict(station="S6")),output=dict(records=[row],action=dict(type="record")))
        receipt=dict(conflict=[],violations=[],accepted=["S6"],remaining=["D6"],source_ids=["first"])
        data=dict(geometry=dict(station="S6"),current_image_id="second",records=[row])
        self.assertTrue(settled_turn(data,q,receipt))
        for key,value in (("conflict",["S6"]),("violations",[1]),("source_ids",[]),
                          ("remaining",["S6"]),("accepted",[])):
            self.assertFalse(settled_turn(data,q,dict(receipt,**{key:value})))
        for extra in (dict(records=[]),dict(current_image_id="first"),dict(pending_recheck={"station":"S6"})):
            self.assertFalse(settled_turn(dict(data,**extra),q,receipt))
        copy=deepcopy(q)
        copy["output"]["action"]["type"]="observe"
        self.assertFalse(settled_turn(data,copy,receipt))
class OnlineEvidence(TestCase):
    def test_complete_report_is_not_a_denied_repair(self):
        from types import SimpleNamespace as Obj
        from research.flexed_v8.intent import Intention
        for attached in (True,False):
            events=[]
            grant=Intention(order=SITES,on_owed=True,on_order=True,on_pair=True)
            ledger=Obj(facts=dict(D5="ID-5",D6="ID-6"),offer=SITES,violations=[],conflict=[])
            r=Obj(intent=grant,log=lambda x,**kw:events.append(x),fresh=lambda:True)
            loop=Obj(robot=r,step=4,ledger=ledger,options=dict(guarded_detail_route=True))
            manager=DetailContinuation()
            if not attached:
                manager.active=(dict(key="D6"),None,dict(key="D5"))
                manager.attached_grant=grant
            reply=dict(action=dict(type="move",goal="H"),report=dict(outcome="accepted",include_verified=True))
            got=manager.receipt(loop,reply,SITES,"D5",attached=("D6","D5") if attached else ())
            self.assertIs(got,reply)
            self.assertEqual(events,["detail-receipt"])
            self.assertFalse(manager.debt or manager.attached_grant or manager.active)

    def histories(self):
        h=history()
        h["two_released"]=[]
        h["read_pairs"]=[]
        h["online_pair_trials"]=[]
        h["released_detail_pairs"]=[dict(group=i,ok=True,duration=6.) for i in range(6)]
        for i in range(4):
            name="g%d"%i
            h["two_released"].append(dict(group=name,block="single",call=4,duration=5.5,status="continues"))
            h["read_pairs"].append(dict(layout=name,block="single",call=4,times=[5.5,5.5],images=[3,4],
                                     observed=["D4","D1"],other="D1",status="complete"))
            h["online_pair_trials"].append(dict(layout=name,block="joint",call=4,duration=6.,terminal=True,
                                           status="complete",images=3))
        return h

    def pick(self,h,leg=3.2):
        s=State(SITES,{k:k in ("S1","S4") for k in SITES},"D4",0.,520.,9,3,220.)
        c=Costs(POSES,h)
        c.travel=lambda a,b:leg
        return select(s,c,dict(OPT,detail_latency_stress=True),"flexed",via="S2")

    def test_orphan_omission_does_not_create_a_fast_clock(self):
        h=self.histories()
        self.assertEqual(self.pick(h)["selected"],"combine")
        self.assertEqual(self.pick(h,leg=6.)["selected"],"single")
        rows=h["online_pair_trials"]
        rows.append(dict(rows[-1],block="other",status="network_error",duration=.001))
        q=self.pick(h)
        self.assertEqual(q["selected"],"single")
        self.assertEqual(q["value"]["live_comparison"]["completed_upper_s"],6.)
        self.assertAlmostEqual(q["value"]["risk_delta"],1./6.)
        self.assertGreater(q["value"]["timing_gain_s"],0.)
        self.assertLess(q["value"]["gain_s"],0.)
        rows[-1]["duration"]=45.
        self.assertEqual(self.pick(h)["value"],q["value"])
        rows[-1].update(status="unbound")
        self.assertEqual(self.pick(h)["why"],"insufficient-live-support")
        rows[-1].pop("status")
        self.assertTrue(live_support(h,4)["incomplete_or_unbound"])
        rows[-1]["terminal"]=False
        self.assertTrue(live_support(h,4)["supported"])
        rows.append(rows[-1])
        with self.assertRaises(ValueError):
            live_support(h,4)

    def test_shared_support_not_row_count_and_no_retrospective_clocks(self):
        h=self.histories()
        rows=h["online_pair_trials"]
        rows[-1].update(status="timeout",duration=45.)
        rows.append(dict(rows[0],layout="unmatched"))
        q=self.pick(h)
        support=q["value"]["live_comparison"]
        self.assertEqual((support["comparable"],support["with_both_clocks"]),(4,3))
        self.assertFalse(support["supported"])
        self.assertEqual(support["max_complete_s"],6.)
        self.assertIsNone(q["value"]["gain_s"])
        self.assertEqual(q["selected"],"single")
        rows[-1].update(duration=float("nan"))
        with self.assertRaises(ValueError):
            live_support(h,4)
        rows[-1]["duration"]=6.
        h["read_pairs"][0]["times"][0]=.001
        self.assertEqual(self.pick(h)["why"],"unverified-live-inputs")
        self.assertIsNone(live_support({},4))
        self.assertFalse(live_support(dict(online_pair_trials=[]),4)["supported"])

    def test_separate_uses_real_serial_reserve(self):
        s=State(SITES,{k:k in ("S1","S4") for k in SITES},"D4",0.,520.,6,3,220.)
        h=self.histories()
        c=Costs(POSES,h)
        p=dict(OPT,fixed_separate=True)
        q=select(s,c,p,"without-history")
        self.assertEqual(q["proof"]["packets"],[["D4"],["D1"]])
        self.assertEqual(q["proof"]["sends"],6)
        self.assertEqual(q["alternative_proof"]["sends"],5)
        self.assertEqual(select(replace(s,sends=5),c,p,"without-history")["selected"],"combine")

    def test_waypoint_charged_only_after_spare_and_no_clock_imputation(self):
        from scripts.flexed_v8_detail_route_lab import waypoint_delta
        def edge(length):
            return dict(min=length,max=length,groups=1,failed=0)
        h=dict(release_routes={"6":{"S6>S4":edge(5.),"S6>D4":edge(6.),"S4>D4":edge(3.),
                                      "S6>D6":edge(3.),"S4>D6":edge(6.)}})
        self.assertEqual(waypoint_delta(h,"D4",6.)["lower_s"],3.)
        self.assertAlmostEqual(waypoint_delta(h,"D4",2.,.04)["lower_s"],-.08)
        self.assertEqual(waypoint_delta(h,"D6",7.)["upper_s"],-3.)
        self.assertFalse(waypoint_delta(h,"D5",7.)["supported"])
        h["release_routes"]["6"]["S6>S4"]["failed"]=1
        self.assertFalse(waypoint_delta(h,"D4",6.)["supported"])
        with self.assertRaises(ValueError):
            waypoint_delta(h,"D4",float("nan"))

    def test_necessary_pair_only_on_full_envelope_and_real_repair_balance(self):
        h=self.histories()
        p=read("config/flexed_v8_mobile_20.json")["policy"]
        s=State(SITES,{k:True for k in SITES},"D6",0.,650.,7,3,185.)
        def pick(x,miss=3):
            return select(x,Costs(POSES,h),p,"flexed",misses=miss)
        for slots in (6,7,8):
            for motion in (183.,184.,185.):
                v=pick(replace(s,sends=slots,motion_left=motion))
                self.assertEqual(v["selected"]=="combine",slots==7 and motion==185.)
                if v["selected"]=="combine":
                    self.assertEqual((v["proof"]["motion"],v["proof"]["seconds"]),(184.,583.))
                    self.assertEqual(v["why"],"joint-continuation")
                    self.assertEqual(v["necessity"]["first_single_minimum"],8)
                    self.assertNotIn("value",v)
        self.assertEqual(pick(replace(s,remaining=583.))["selected"],"single")
        t=replace(s,at="D2",sends=5,facts=dict(s.facts,D6="6",D5="5",D4="4",D3="3"))
        self.assertEqual(pick(t)["why"],"joint-continuation")
        v=pick(t,2)
        self.assertNotIn("necessity",v)
        self.assertIn("value",v)
        self.assertEqual(v["proof"]["miss_allowance"],2)
        self.assertEqual(pick(t,4)["why"],"no-admitted-layout")
        h["released_detail_pairs"][0]["ok"]=False
        self.assertEqual(pick(t)["selected"],"single")

    def test_late_or_updated_permission_and_three_losses(self):
        from scripts.flexed_v8_late_pairs import late
        p=read("config/flexed_v8_mobile_20.json")["policy"]
        h=self.histories()
        for method in ("flexed","without-history"):
            for omissions in ((),("D5",),("D6","D5"),("D6","D6","D5"),("D5","D4","D1")):
                row=late(h,p,omissions,method=method)
                self.assertTrue(row["complete"])
                self.assertEqual(row["sent"],11+len(omissions))
                self.assertEqual(row["fields"],12)
                self.assertEqual(row["reached"][-1],"H")
                self.assertEqual(row["authorizations"][0],7)
                self.assertEqual(row["decisions"][0]["why"],"joint-continuation")
                self.assertEqual(len(row["paired"]),3)
            changed=late(h,p,("D6","D3"),method=method,change="unrelated")
            self.assertTrue(changed["complete"])
            self.assertEqual([v["left"] for v in changed["decisions"]],[3,2,1])
            self.assertFalse(late(h,p,("D5",)*4,method=method)["complete"])
            urgent=late(h,p,("D5","D6"),method=method,change="immediate")
            self.assertEqual(urgent["asks"][6:8],[["D6","D5"],["D6"]])
            self.assertTrue(urgent["complete"])
            self.assertNotEqual(urgent["decisions"][1]["why"],"carry-over")
            for k in ("on_order","on_owed","on_pair"):
                result=late(h,p,("D5","D6"),method=method,change=k)
                self.assertFalse(result["complete"])
                self.assertEqual(result["sent"],14)
                self.assertFalse(result["remaining"])
                self.assertEqual(result["reached"][-1],"H")
                self.assertEqual(result["paired"],[["D6","D5"]])

    def test_one_single_can_remain_in_a_joint_schedule(self):
        from scripts.flexed_v8_late_pairs import late
        p=read("config/flexed_v8_mobile_20.json")["policy"]
        for code in ("111110","100111","111001"):
            bits=tuple(x=="1" for x in code)
            at="D%d"%(code.rindex("1")+1)
            r=late(self.histories(),p,(at,)*3,bits=bits,method="flexed")
            self.assertTrue(r["complete"])
            self.assertEqual(r["experienced"],{at:3})
            self.assertTrue(any(row["left"]==0 for row in r["decisions"]))
            self.assertNotIn("joint-continuation",[r["decisions"][0]["why"]])

    def test_change_the_partner_only_with_a_live_admissible_option(self):
        from scripts.flexed_v8_late_pairs import late
        p=read("config/flexed_v8_mobile_20.json")["policy"]
        h=self.histories()
        for method in ("flexed","without-history"):
            r=late(h,p,("D3","D3"),method=method,change="denied")
            self.assertTrue(r["complete"])
            self.assertEqual(r["sent"],13)
            self.assertEqual(len(r["mutations"]),8)
            self.assertEqual(r["paired"],[["D6","D5"],["D4","D2"],["D3","D1"]])
            self.assertEqual(r["decisions"][1]["why"],"reassigned-pair")
            for label in ("withdraw","blocked","urgent","new-denial"):
                r=late(h,p,("D3","D3"),method=method,change=label)
                self.assertFalse(r["complete"])
                self.assertEqual(r["reached"][-1],"H")
                self.assertEqual(r["paired"],[["D6","D5"]])
