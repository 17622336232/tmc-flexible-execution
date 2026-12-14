"""Causal admission, revocation and reporting for a paid survey approach."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8 import packet_stage as stage,packet_audit
from research.flexed_v8.mobile import Ledger,State
from scripts.flexed_v8_packet_envelope import ROW,CFG,independent
from scripts.flexed_v8_packet_controls import clocked
from research.flexed_v8.referee import read
from test_flexed_v8_role_timing import corpus

OPT=read(CFG)["policy"]
CARRY=dict(seconds=541.25,motion=121.,sends=10)
S=State(ROW,{"S1":True,"S2":False,"S3":True},"S6",0.,687.,11,4,217.)


class ResourceTests(TestCase):
    def test_first_override_and_repeated_missing(self):
        def check(x=S,**guard):
            return stage.capacity(x,"D3","S4",OPT,CARRY,**guard)
        p=check()
        self.assertEqual((p["seconds"],p["motion"],p["sends"]),(685.75,211.,10))
        self.assertEqual(p["limiting"]["seconds"]["route"],["D4","D6","S5","D5","D3","D1"])
        other=independent(S.facts,ROW[3:],OPT)
        self.assertTrue(all(p["tail"][k]>=v for k,v in other["maximum"].items()))
        self.assertEqual(check(backups=False)["why"],"time")
        self.assertEqual(check(concurrent=False)["why"],"time")
        for k,v in (("motion_left",211.),("sends",9),("remaining",685.75),("age",48.),
                    ("at","S5"),("shutter",False),("facts",dict(S.facts,S6=False))):
            self.assertFalse(check(replace(S,**{k:v}))["ok"])
        for dest,via in (("D5","S4"),("D1","S4"),("D3","D4"),("D3","S6")):
            self.assertIsNone(stage.scope(S,dest,via))

    def test_layouts_and_service_age(self):
        h=corpus()
        tag=stage.scope(S,"D3","S4")
        h["open_packets"]=[dict(group=str(i),known=2,outstanding=2,status="use",mode="triple",
                                pressed=True) for i in range(4)]
        def value(age=0.):
            return stage.benefit(tag,h,age,5.4,5.4,OPT)
        self.assertGreater(value()["gain"],OPT["margin"])
        self.assertLess(value(5.)["gain"],0.)
        h["open_packets"]=h["open_packets"][:3]*30
        self.assertLess(value()["gain"],0.)
        for r in h["open_packets"]:
            r["group"]="same"
        self.assertEqual(value()["why"],"insufficient-transfer-support")
        h["terminal_triples"][0]["ok"]=False
        self.assertEqual(value()["why"],"quality")

    def test_source_bijection_and_positive_blocks(self):
        ledger=Ledger(ROW,"old")
        group=ROW[3:]
        rows=[dict(station=k,image_id=k+"-exposure") for k in group]
        ledger.rows={k:dict(facts=dict(cracked=False),evidence_image_id=k+"-exposure") for k in group}
        self.assertTrue(stage.complete_negative(rows,group,ledger))
        for alternate in (rows[1:],rows+rows[:1],rows[::-1],[{},*rows[1:]],
                [dict(rows[0],image_id="S5-exposure"),*rows[1:]]):
            self.assertFalse(stage.complete_negative(alternate,group,ledger))
        ledger.rows["S4"]["facts"]["cracked"]=True
        self.assertFalse(stage.complete_negative(rows,group,ledger))

    def test_control_loop_after_revocation(self):
        r=clocked(corpus(),"repair-revoke",(True,False,True),("S5","S6"))
        self.assertTrue(r["complete"])
        self.assertEqual(r["held"],["S5"])
        self.assertEqual(r["questions"][2:6],[["S5"],["D4"],["S6"],["D6"]])
        rev=next(v for v in r["packet_events"] if v["event"]=="sweep-repair-revoked")
        self.assertEqual(rev["cancelled"],["S6"])
        self.assertIn("S6",rev["pending"])
        self.assertNotIn("D6",rev["pending"])

    def test_same_directive_preserves_new_releases(self):
        r=clocked(corpus(),"same",(True,False,True),same_owed_goal=True)
        end=r["packet_stages"][-1]
        self.assertTrue(r["complete"])
        self.assertEqual((end["event"],end["added"]),("packet-stage-continued",["D4","D6"]))
        self.assertEqual(end["owed"],["D1","D3","D4","D6"])
        self.assertEqual(r["order"][6:8],["via-S4","D3"])
        self.assertTrue(all(k in r["order"] for k in end["owed"]))
        for mode in ("same-revoked","same-urgent","other"):
            q=clocked(corpus(),mode,(True,False,True),same_owed_goal=True)
            self.assertEqual(q["packet_stages"][-1]["event"],"packet-stage-restored")

    def test_protected_turn_and_timeout(self):
        r=clocked(corpus(),"slow-all",(True,True,True),("S5","S5","D3"),remaining=687.,travel=217.)
        self.assertTrue(r["complete"])
        self.assertEqual(r["order"][6:12],["via-S4","S6","D4","D6","S5","D5"])
        self.assertIn((6,"S5"),r["advances"])
        self.assertNotIn((5,"S5"),r["advances"])
        ev=r["packet_events"]
        repair=next(x for x in ev if x["event"]=="sweep-repair")
        spare=next(x for x in ev if x["event"]=="sweep-spare" and x["site"]=="S5")
        self.assertEqual(repair["exposure"],spare["exposure"])
        log=[]
        with self.assertRaises(TimeoutError):
            clocked(corpus(),"raise",signals=log)
        self.assertEqual((log[-1]["event"],log[-1]["at"]),("packet-stage-restored","S6"))


class StageAudit(TestCase):
    def test_actual_approach_and_rejection_controls(self):
        via=dict(step=2,at="S6",target="D3",via="S4")
        ids={k:k+"a" for k in ROW[3:]}
        spare={k:k+"b" for k in ids}
        log=[dict(event="work-update",call=i,on_owed=True) for i in (1,2)]
        log+=[dict(event="postponed",reason="confirmed-forward-sweep",step=1,t=2.,site="D3")]
        log+=[dict(event="sweep-spare",site=k,t=4.,exposure=spare[k],original=v) for k,v in ids.items()]
        log+=[dict(via,event="packet-stage-choice",t=5.,selected="stage",left_s=687.,left_motion=217.,
            left_sends=11,exposures=spare,proof=dict(ok=True,seconds=685.,motion=211.,sends=10))]
        log+=[dict(via,event="packet-stage-start",t=5.1),dict(via,event="packet-stage-landed",t=10.),
             dict(via,event="packet-stage-continued",t=11.1,sources=ids,owed=["D3"])]
        receipts={1:dict(t=1.,source_ids=["f"],accepted=["S3"],offer=ROW,remaining=["D3",*ids]),
                  2:dict(t=11.,source_ids=list(ids.values()),accepted=list(ids),remaining=["D3"])}
        for v in receipts.values():
            v.update(violations=[],conflict=[])
        def statement(k,v):
            return dict(object_id=k,facts=dict(cracked=v),evidence_image_id=ids.get(k,"f"))
        action=dict(type="move",goal="D3")
        calls=[dict(output=dict(action=action,records=[statement("S3",True)])),
           dict(input=dict(pending_surveys=[dict(station=k,image_id=v) for k,v in ids.items()]),
                output=dict(action=action,records=[statement(k,False) for k in ids]))]
        g=dict(strict=True,evidence=dict({k:dict(call=2,source=v) for k,v in ids.items()},
                D3=dict(call=3,camera=14.)))
        def result(journal=log,grade=g):
            return packet_audit.verify(journal,{2:(3.,10.9)},[(1.,2.2,"photo","S4"),
                    (5.2,9.8,"move","via-S4")],grade,receipts,calls)[0]
        self.assertTrue(result()["delivered"])
        self.assertFalse(result(grade=dict(g,strict=False))["delivered"])
        self.assertRaises(ValueError,result,[v for v in log if v.get("site")!="S6"])
        bad=deepcopy(log)
        bad[-1]["sources"]["S5"]="invalid"
        self.assertRaises(ValueError,result,bad)
        calls[1]["output"]["records"][2]["facts"]["cracked"]=True
        self.assertRaises(ValueError,result)
        log[-1].update(added=["D6"],owed=["D3","D6"])
        self.assertRaises(ValueError,result)
        receipts[2]["remaining"].append("D6")
        self.assertFalse(result()["delivered"])
        g["evidence"]["D6"]=dict(call=4,camera=18.)
        self.assertTrue(result()["delivered"])
