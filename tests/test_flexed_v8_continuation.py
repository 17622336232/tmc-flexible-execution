"""One authority boundary across independent, named and gated observations."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.commission import update
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.intent import Intention
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_row import public_controls
from test_flexed_v8_commission import FILTERS,ORDERS,CASES
from test_flexed_v8_cross import Synthetic,Flight,SITES,CONFIGS,COHORT

GATED=(*CONFIGS,COHORT,read("config/flexed_v8_cross_04.json"))


class Reply(Synthetic):
    def request(self,prompt,data,images):
        r=super().request(prompt,data,images)
        if self.calls==1:
            assert "on_read" in prompt
            r["work"].update(on_read=self.mode,on_survey=self.group,on_finish="return_verified",
                             on_owed="cancel",on_pair_leg=self.leg,after_survey=list(self.after))
            return r
        if data.get("question_photos"):
            self.asks.append([v["view"] for v in data["question_photos"]])
            assert len(images)==len(self.asks[-1])
            assert "question_photos" in prompt
            result={"records":r["records"]}
            if self.damage=="advice":
                result.update(status="Info only",action=dict(type="move",goal="H"))
            if self.calls==2 and self.damage=="omit":
                result["records"]=r["records"][1:]
                self.observed.pop("S1",None)
                self.done.pop("S1",None)
                if self.spec.collective:
                    self.done={k:False for k in self.done}
            if self.calls==2 and self.damage=="revoke":
                result.update(work=None)
                self.observed={}
                self.done={}
            return result
        return r


def run(cfg,values,mode,*,group="group",after=SITES,damage=None,prior=None,leg="released_leg"):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        settings=public_controls(cfg)
        settings.update(separate_grants=True,inspection=replace(settings["inspection"],max_surveys=4))
        flight=Flight(root/"raw")
        flight.goals=dict(stations(cfg["transfer"]["scene"],4),H=flight.goals["H"])
        flight.visited={}
        from test_flexed_v8_cross import SharedSurvey
        h=prior or SharedSurvey.history(6.)
        robot=control.RowRobot(flight,dict(h,leg_span=4.5),settings,root)
        actor=Reply("flexed",settings["inspection"],values)
        actor.asks=[]
        actor.explicit=True
        actor.leg=leg
        actor.mode,actor.group,actor.after,actor.damage=mode,group,after,damage
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="controller")):
            r,_=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
                model=actor,trace=Timeline(root/"timeline.jsonl"),method="flexed",settings=settings,started=monotonic())
        log=lines(root/"scheduler.jsonl")
        assert not robot.ledger.violations and not robot.ledger.conflict
        if damage in ("revoke","omit"):
            assert not any(e["event"]=="stage-follow" for e in log)
            assert not any(e["event"]=="standing-finish" and e["step"]==2 for e in log)
        if actor.spec.collective:
            best=(min if actor.spec.op=="all_min" else max)(values)
            needed=[i for i,v in enumerate(values,1) if v==best]
        else:
            needed=[i for i,v in enumerate(values,1) if v]
        assert r["outcome"]=="accepted" and flight.active=="H"
        assert {v["object_id"] for v in r["records"]}==set(SITES)|{"D"+str(i) for i in needed}
        for row in r["records"]:
            assert read(root/(row["evidence_image_id"]+".json"))["key"]==row["object_id"]
        return actor.asks,flight.route,log


class Continuation(TestCase):
    def test_missing_preference_never_grants_a_role(self):
        for cfg in (*FILTERS,*ORDERS):
            sensor=public_controls(cfg)["inspection"]
            w=dict(sweep=list(SITES),detail_if="none",finish="H",on_survey="group",
                   on_read="probe",basis="unrecognized",on_finish="return_verified")
            for immediate in (True,False):
                b=Ledger(SITES,"v",schema=sensor)
                robot=SimpleNamespace(separate_grants=True,ledger=b,intent=Intention(),plan_access=True,
                      scene=dict(catalog=dict(scene_conditions=dict(dynamic=False))),log=lambda *a,**kw:None)
                r=dict(work=w,action=dict(type="move",goal="S1",immediate=immediate))
                auth=update(robot,r,"S1",first=True)
                self.assertEqual(auth.on_survey,not immediate)
                self.assertEqual(auth.on_finish,not immediate)
                self.assertFalse(robot.probe_basis or robot.camera_order)
                self.assertFalse(update(robot,dict(r,work=None),"S1",first=False).order)

    def test_normalization_preserves_order_but_cannot_complete_a_partial_list(self):
        from research.flexed_v8.continuation import plan_references
        from itertools import permutations
        for mode in ("each","together"):
            for ordering in permutations(SITES):
                instructions=dict(work=dict(on_read=mode,after_survey=["D"+k[1:] for k in ordering]))
                self.assertEqual(plan_references(instructions,SITES)["work"]["after_survey"],list(ordering))
                self.assertTrue(all(k.startswith("D") for k in instructions["work"]["after_survey"]))
        for seq in (None,"D1,D2,D3,D4",["D1","D1","D3","D4"],["S3","D2","D4","D1"],
                    ["D2","D3","D4"],["D2","D3","D4",{}],["D2","D3","D4","D5"]):
            inp=dict(work=dict(on_read="together",after_survey=seq))
            self.assertIs(plan_references(inp,SITES),inp)
        for cfg in GATED:
            values=(2,2,2,2) if cfg in GATED[2:] else (True,True,True,True)
            packet,path,log=run(cfg,values,"together",after=("D4","D3","D2","D1"))
            self.assertTrue(any(v["event"]=="recheck-alias-resolved" for v in log))
            self.assertEqual(path,list(SITES)+["D4","D3","D2","D1","H"])
            self.assertEqual(packet[0],list(SITES))

    def test_gated_including_ties_and_negative_findings(self):
        for cfg in GATED:
            values=(2,3,3,2) if cfg in GATED[2:] else (True,False,False,True)
            with self.subTest(name=cfg["id"]):
                asks,route,events=run(cfg,values,"together")
                self.assertEqual(asks[0],list(SITES))
                self.assertEqual(len(asks),3)
                self.assertEqual(route[:4],list(SITES))
                self.assertEqual(route[-1],"H")
                self.assertFalse(any(e["event"]=="postponed" for e in events))
                decision=next(e for e in events if e["event"]=="survey-choice")
                self.assertTrue(decision["proof"]["ok"])
                self.assertEqual(decision["proof"]["tail"]["declared_cases"],15 if cfg in GATED[2:] else 16)
                self.assertEqual(decision["why"],"preserve-authorized-stage-plan")

    def test_reading_metadata_never_sets_the_goal(self):
        for cfg in GATED:
            values=(2,3,3,2) if cfg in GATED[2:] else (True,False,False,True)
            for mode in ("each","together"):
                tasks,route,log=run(cfg,values,mode,damage="advice")
                self.assertEqual(route[-1],"H")
                self.assertEqual(route.count("H"),1)
                self.assertEqual(len(tasks),3 if mode=="together" else 6)
                self.assertEqual(sum(e["event"]=="stage-follow" for e in log),len(tasks))
                self.assertEqual(sum(e["event"]=="sensor-advice-ignored" for e in log),len(tasks))
                self.assertFalse(any(e["event"]=="stage-control-returned" for e in log))

    def test_group_is_not_required_for_separate_reading(self):
        for cfg in GATED:
            values=(1,2,2,1) if cfg in GATED[2:] else (True,False,True,False)
            asks,route,events=run(cfg,values,"each",group="cancel")
            self.assertEqual(len(asks),6)
            self.assertTrue(all(len(g)==1 for g in asks))
            if cfg in GATED[:2]:
                self.assertEqual(route[:3],["S1","D1","S2"])
            else:
                self.assertEqual(route[:4],list(SITES))

    def test_abstention_must_recover_and_revocation_is_not_receipt(self):
        for cfg in GATED:
            values=(1,2,2,1) if cfg in GATED[2:] else (True,False,True,False)
            for damage in ("omit","revoke"):
                with self.subTest(group=cfg["id"],damage=damage):
                    calls,route,events=run(cfg,values,"together",damage=damage)
                    self.assertEqual(calls,[list(SITES)])
                    self.assertTrue(any(e["event"]=="stage-control-returned" for e in events))
                    received=next(e for e in events if e["event"]=="receipt" and e["call"]==2)
                    self.assertEqual(len(received["accepted"]),3 if damage=="omit" else 0)
                    if damage=="revoke":
                        self.assertFalse(received["offer"])

    def test_independent_grants_confirmed_in_each_camera_mode(self):
        sensor=public_controls(FILTERS[0])["inspection"]
        for mode,group in (("each","group"),("each","cancel"),("together","group"),("together","cancel")):
            robot=SimpleNamespace(ledger=Ledger(SITES,"v",schema=sensor),intent=Intention(),
                plan_access=True,separate_grants=True,log=lambda *a,**kw:None,
                scene=dict(catalog=dict(scene_conditions=dict(dynamic=False))))
            w=dict(sweep=list(SITES),detail_if="none",finish="H",on_survey=group,on_finish="return_verified",
                   tests=[["box_count",">",2]],on_read=mode)
            grant=update(robot,dict(work=w,action=dict(type="move",goal="S1")),"S1",first=True)
            self.assertEqual(grant.on_survey,group=="group")
            self.assertEqual(robot.probe_basis,mode if group=="group" else None)
            self.assertEqual(bool(robot.camera_order),mode=="each" or group=="group")

    def test_descriptions_in_camera_advice_do_not_create_moves(self):
        from research.flexed_v8.continuation import sensor_only
        rows=[dict(evidence_image_id="p")]
        for k in ("next_action","action"):
            for note in ("purpose","reason","note","description"):
                suggestion=dict(move_to="S4",**{note:"H"})
                p={"records":rows,k:suggestion}
                self.assertEqual(sensor_only(p,SITES),{"records":rows})
                self.assertEqual(p[k],suggestion)
                for change in (dict(stop=True),dict(immediate=True),dict(report={}),dict(work=None),
                               dict(type="submit"),dict(move_to="X"),dict(goal="H"),{note:{"stop":True}}):
                    q=dict(p,**{k:dict(suggestion,**change)})
                    self.assertIs(sensor_only(q,SITES),q)
                for key in ("stop","report","work","cancel"):
                    q=dict(p,**{key:None})
                    self.assertIs(sensor_only(q,SITES),q)

    def test_old_camera_names_are_rejected_on_new_interface(self):
        sensor=public_controls(FILTERS[0])["inspection"]
        for mode in (dict(on_read="probe",basis="together"),dict(on_read="follow"),
                     dict(on_read="each",basis="each"),dict(on_read="probe",basis="each")):
            robot=SimpleNamespace(ledger=Ledger(SITES,"v",schema=sensor),intent=Intention(),
                plan_access=True,separate_grants=True,log=lambda *a,**kw:None,
                scene=dict(catalog=dict(scene_conditions=dict(dynamic=False))))
            w=dict(sweep=list(SITES),detail_if="none",finish="H",on_survey="group",on_finish="return_verified",
                   tests=[["box_count",">",2]],**mode)
            grant=update(robot,dict(work=w,action=dict(type="move",goal="S1")),"S1",first=True)
            self.assertTrue(grant.on_survey and grant.on_finish)
            self.assertFalse(robot.probe_basis or robot.camera_order)

    def test_early_motion_requires_independent_complete_history(self):
        from test_flexed_v8_cross import SharedSurvey
        for usable in (True,False):
            prior=SharedSurvey.history(9.)
            prior["stage_clock"]=[dict(n=1,role=k,status="complete",duration=5.,block=str(i))
                                  for k in ("S","D") for i in range(4 if usable else 3)]
            cfg=GATED[-1]
            asks,route,events=run(cfg,(2,3,3,1),"each",after=SITES[::-1],prior=prior)
            self.assertEqual(len(asks),6)
            self.assertEqual(route,list(SITES)+["D3","D2","H"])
            moves=[r for r in events if r["event"]=="advance"]
            if usable:
                self.assertEqual([e["site"] for e in moves],["S2","S3","S4","D2"])
                _,_,denied=run(cfg,(2,3,3,1),"each",after=SITES[::-1],prior=prior,leg="cancel")
                self.assertFalse([e for e in denied if e["event"]=="advance" and e["site"].startswith("D")])
            else:
                self.assertFalse(moves)

class TransferMechanism(TestCase):
    def test_frozen_probes_and_both_preference_directions(self):
        from scripts.flexed_v8_generalization import config
        from test_flexed_v8_read_plan import trial,first
        for n in (28,31):
            cfg=config(n)
            for mode,cost,expected in (("each",5.,"combine"),("together",40.,"single")):
                roles,events=trial(cfg,None,cost,single=6.,mode=mode)
                self.assertEqual(first(events)["selected"],expected)
                self.assertEqual(first(events)["comparison"]["incumbent"],mode)
                self.assertEqual(roles,["whole"] if expected=="combine" else ["read"]*4)
            roles,events=trial(cfg,None,4.,mode="each",grant="cancel")
            self.assertNotIn("whole",roles)

    def test_staged_chronology_and_natural_boundaries(self):
        from scripts.flexed_v8_generalization import FOLLOW_UP,path,config,validate
        from scripts.flexed_v8_row import public_controls
        for n in FOLLOW_UP:
            cfg=read(path(n))
            self.assertEqual(cfg,config(n))
            self.assertEqual(validate(cfg),n)
            s=public_controls(cfg)
            self.assertTrue(s["separate_grants"])
            self.assertEqual(s["inspection"].max_surveys,4)
            self.assertFalse(set(s)&{"seed","family","id","order","cohort","conditions"})
            if cfg["transfer"].get("mode")!="survey":
                asks,route,events=run(cfg,(1,2,2,1) if n==29 else (True,False,True,False),
                                      "together",after=SITES[::-1])
                self.assertEqual(asks[0],list(SITES))
                self.assertEqual(route[:4],list(SITES))
                self.assertEqual(route[-1],"H")

    def test_service_history_has_no_station_pitch_dependency(self):
        from scripts.flexed_v8_generalization import config
        from research.flexed_v8.mobile import Costs,State
        from research.flexed_v8.continuation import controller_choice as whole
        from test_flexed_v8_cross import SharedSurvey
        from test_flexed_v8_mobile import MAP
        for n in (29,30):
            cfg=config(n)
            h=SharedSurvey.history(12.)
            h["stage_controls"]=[dict(group="prior%d"%i,valid=True,duration=[12.]*4) for i in range(4)]
            opt=dict(cfg["policy"],stage_controls=True)
            prices=Costs(dict(stations(cfg["transfer"]["scene"],4),H=MAP["H"]),h)
            sensor=public_controls(cfg)["inspection"]
            grant=Intention(SITES,on_finish=True,on_survey=True,on_owed=False,after_survey=SITES[::-1])
            book=Ledger(SITES,"v",schema=sensor)
            state=control.State(SITES,{},"S1",0.,690.,13,3,230.,verified_finish=True,
                                collective_tails=book.continuations())
            def pick(g=grant,**changes):
                return whole(replace(state,**changes),prices,opt,g,"flexed")
            measured=pick()
            self.assertEqual(measured["ordered_layouts"],4)
            self.assertEqual(measured["selected"],"combine")
            self.assertEqual(pick(replace(grant,on_owed=True,on_survey=False))["selected"],"single")
            for key,value in (("sends",3),("remaining",130.),("motion_left",8.)):
                self.assertEqual(pick(**{key:value})["selected"],"single")
            h["stage_controls"][0]["valid"]=False
            self.assertEqual(pick()["why"],"no-matched-stage-controller")
