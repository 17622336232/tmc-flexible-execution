"""Adverse boundary checks for a proposed sweep before any model calls."""
from dataclasses import replace
from unittest import TestCase
from research.flexed_v8 import sweep
from research.flexed_v8.referee import read
from research.flexed_v8.mobile import State,Costs
from scripts.flexed_v8_sweep_lab import trial
from test_flexed_v8_survey_loop import HISTORY,SITES,POSES,EXAMPLES


CFG=read("config/flexed_v8_pressure_02.json")
OPT=dict(CFG["policy"],sweep_pipeline=True,sweep_renew=True,compute_ms=140)
S=State(SITES,{},"S1",0.,709.,13,3,235.,verified_finish=False)


def history(duration=6.,t=5.2,ok=True):
    mobile=[dict(block=str(i)+"/flexed",role="S",outcome=bool(i%2),status="complete",duration=t,n=n)
            for i in range(7) for n in (2,3)]
    samples=[dict(r,duration=duration,ok=ok) for r in EXAMPLES]
    return dict(HISTORY,mobile=mobile,adjacent_surveys=samples)


class SweepBudget(TestCase):
    def test_joint_limits(self):
        p=sweep.reserve(S,OPT)
        self.assertEqual((p["cases"],p["seconds"],p["motion"],p["sends"]),(448,707.5,166.,13))
        for value in (dict(remaining=707.5),dict(sends=12),dict(motion_left=166.),
                      dict(at="S2"),dict(order=("S1","S2","S3","S2")),dict(shutter=False),
                      dict(facts={"S1":False}),dict(age=.02)):
            self.assertFalse(sweep.reserve(replace(S,**value),OPT)["ok"])
        self.assertFalse(sweep.reserve(S,dict(OPT,retained_sources=False))["ok"])
        self.assertFalse(sweep.reserve(S,dict(OPT,photo_bound=17.))["ok"])

    def test_preparation_consumes_real_remaining_time(self):
        p=sweep.reserve(S,OPT)
        t=S.remaining-21.5
        def check(credit):
            return sweep.paid(S,OPT,p,packet=0,now=t-credit,left=226.,slots=12,pending=True)
        self.assertTrue(check(0.)["ok"])
        self.assertFalse(check(6.699)["ok"])
        self.assertTrue(check(6.699-16.)["ok"])
        self.assertFalse(sweep.paid(S,OPT,p,packet=0,now=700.,left=226.,slots=11,pending=True)["ok"])

    def test_same_facts_can_require_another_choice(self):
        def choose(h=history(),options=OPT,on=True,method="flexed"):
            return sweep.propose(S,Costs(POSES,h),options,method,on)["selected"]
        self.assertEqual(choose(),"combine")
        self.assertEqual(choose(history(duration=12.)),"single")
        self.assertEqual(choose(history(duration=12.),method="without-history"),"combine")
        self.assertEqual(choose(history(t=1.5)),"single")
        self.assertEqual(choose(history(ok=False)),"single")
        self.assertEqual(choose(options=dict(OPT,sweep_extra_risk=.05)),"single")
        self.assertEqual(choose(on=False),"single")
        h=history()
        h["mobile"].append(dict(h["mobile"][0],outcome=None,status="timeout",duration=45.))
        self.assertEqual(choose(h),"combine")
        h["mobile"][-1]["duration"]=9.
        self.assertEqual(choose(h),"single")

    def test_paid_exit_survives_misses_but_never_anticipates_a_positive(self):
        past={k:True for k in SITES}
        x=replace(S,at="D6",facts=past,remaining=535.,sends=9,motion_left=176.)
        option=sweep.return_option(x,OPT,3)
        self.assertEqual(option["target"],"D5")
        self.assertGreater(option["proof"]["serial_s"],535.)
        self.assertIsNone(sweep.return_option(replace(x,sends=8),OPT,3))
        self.assertIsNone(sweep.return_option(replace(x,remaining=210.),OPT,3))
        self.assertIsNone(sweep.return_option(replace(x,remaining=705.),OPT,3))
        self.assertIsNone(sweep.return_option(replace(x,at="D4"),OPT,3))
        # After two S misses the third reading may still be absent. There
        # is room for one other real photo, not permission for a close-up.
        last=replace(x,at="S1",facts={**{k:True for k in SITES[1:]},
                    **{"D"+k[1:]:"done" for k in SITES[1:]}},remaining=239.,sends=3)
        avoid=sweep.return_option(last,OPT,1)
        self.assertIsNotNone(avoid)
        self.assertEqual(avoid["selected"],"wait")
        self.assertIsNone(avoid["target"])

    def test_real_control_loop_and_status_changes(self):
        h=history()
        for action in ("request-id","cancel","immediate","no-consent"):
            rec=trial(h,behavior=action,delay=.055,sweep_renew=True,compute_ms=150)
            self.assertTrue(rec["complete"],rec)
            if action=="request-id":
                self.assertIn("D2",rec["deferred"])
                self.assertEqual(rec["questions"][:3],[["S1","S2"],["S3","S4"],["S5","S6"]])
            elif action=="no-consent":
                self.assertEqual(rec["spares"],0)
            else:
                self.assertNotIn("D2",rec["deferred"])
                self.assertEqual(rec["questions"][1],["D2"])

    def test_optional_spares_and_fresh_repairs(self):
        h=history()
        before=trial(h,delay=.055,compute_ms=150)
        after=trial(h,delay=.055,sweep_renew=True,compute_ms=150)
        self.assertEqual(before["questions"],after["questions"])
        self.assertGreater(before["spares"],after["spares"])
        for missing in (("S1",)*3,("S2","S4","D6"),("S4","S6","D2"),("D5","D4","D1")):
            row=trial(h,missed=missing,sweep_renew=True,compute_ms=150)
            self.assertTrue(row["complete"],row)
            self.assertLessEqual(row["dispatches"],14)
            self.assertEqual(row["consumed"],15)
        self.assertFalse(trial(h,missed=("S1",)*6,sweep_renew=True,compute_ms=150)["complete"])
class SubsequentDecision(TestCase):
    def test_suffix_preserves_debt(self):
        opts=dict(OPT,sweep_restart=True,joint_deadline_risk=True)
        s=replace(S,at="S3",sends=11,remaining=684.,motion_left=226.)
        for bit,yes in (("00",True),("01",True),("10",True),("11",False)):
            q=replace(s,facts={k:v=="1" for k,v in zip(SITES[:2],bit)})
            p=sweep.reserve(q,opts)
            self.assertEqual(p["ok"],yes)
            self.assertEqual(p["sends"],10+bit.count("1"))
            self.assertEqual(p["packets"],[["S3","S4"],["S5","S6"]])
            if yes:
                self.assertEqual(sum(k.startswith("D") for k in q.work()),len(p["owed"]))
        same=replace(s,facts={"S1":True,"D1":"bound","S2":True})
        self.assertEqual(sweep.reserve(same,opts)["owed"],["D2"])
        for invalid in (dict(S1=False,S2=False,D2="x"),dict(S2=True),dict(S1=1,S2=True),
                        dict(S1=False,S2=False,unknown=True)):
            self.assertFalse(sweep.applicable(replace(s,facts=invalid),opts))

    def test_loss_scenarios_and_risk_are_separate(self):
        options=dict(OPT,sweep_restart=True,joint_deadline_risk=True)
        s=replace(S,at="S3",facts={"S1":False,"S2":False},sends=11)
        h=history(t=7.)
        h["adjacent_surveys"]=[dict(x,source_kind="returned-packet",status="bound",returned=True,binding=True)
                               for x in h["adjacent_surveys"]]
        c=Costs(POSES,h)
        c.feedback.extend((("S1",6.),("S2",6.)))
        pre=sweep.propose(s,c,options,"flexed",True)
        self.assertEqual(pre["selected"],"combine")
        self.assertEqual(pre["value"]["attachments"],3)
        self.assertEqual(pre["value"]["local_count"],2)
        self.assertEqual(pre["value"]["spare_s"],0.)
        self.assertEqual(sweep.propose(s,c,dict(options,sweep_extra_risk=.000001),"flexed",True)["why"],"extra-risk")
        h["adjacent_surveys"].append(dict(case=100,source_kind="returned-packet",status="deadline",
                    sources=[95,96],ok=False,duration=44.99,returned=False,binding=None))
        price=sweep.propose(s,c,options,"flexed",True)
        self.assertEqual(price["why"],"deadline-sensitive")
        self.assertEqual(price["selected"],"single")
        self.assertGreater(price["value"]["shared_gain_s"],.25)
        self.assertLess(price["value"]["specific_gain_s"],0.)
        self.assertEqual(price["value"]["paired_online"],6)
        self.assertEqual(price["value"]["paired_expired"],1)
        h["adjacent_surveys"][-1].update(returned=True,binding=False)
        self.assertEqual(sweep.propose(s,c,options,"flexed",True)["why"],"unsupported-pair")
