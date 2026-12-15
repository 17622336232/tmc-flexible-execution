"""Semantic equivalence, timing and source checks on the ordinary response path."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from research.flexed_v8.relation_terms import verified
from research.flexed_v8.inspection import Inspection
from research.flexed_v8.task_constraints import bind_relation
from scripts.flexed_v8_generalization import config
from scripts.flexed_v8_row import public_controls
from test_flexed_v8_timing_protocol import make


class Terms(TestCase):
    def test_domains_not_threshold_literals(self):
        base=public_controls(config(43))["inspection"]
        def denotation(op,v):
            return {i for i in range(14) if {"lt":i<v,"le":i<=v,"gt":i>v,"ge":i>=v,"eq":i==v}[op]}
        for op in ("lt","gt","eq"):
            for limit in range(1,10):
                schema=replace(base,limit=limit,op=op)
                for alt,symbol in [("lt","少于"),("le","至多"),("gt","超过"),("ge","至少"),("eq","等于")]:
                    for value in range(12):
                        same=denotation(alt,value)==denotation(op,limit)
                        typed=dict(field=schema.first,op=alt,value=value)
                        self.assertEqual(bool(verified(typed,schema)),same)
                        self.assertEqual(bool(verified(schema.first+symbol+str(value),schema)),same)

    def test_field_types_and_negative_orders(self):
        spec=Inspection.load(config(22)["transfer"])
        self.assertEqual(verified({"field":"blocked","op":"eq","value":False},spec),"typed")
        self.assertTrue(verified("同一处 Sn 的 blocked 等于 false 时，核对对应 Dn 的 extinguisher present",spec))
        for value in (None,True,"false",0,1,.0):
            self.assertIsNone(verified(dict(field="blocked",op="eq",value=value),spec))
        global_spec=public_controls(config(45))["inspection"]
        self.assertEqual(verified(dict(field=global_spec.first,op="all_max",value=None),global_spec),"typed")
        self.assertIsNone(verified(dict(field=global_spec.first,op="all_min",value=None),global_spec))
        self.assertIsNone(verified("box_count>0",global_spec))
        self.assertIsNone(verified("all_max(box_count) OR true",global_spec))

    def test_whole_expression_no_implicit_additional_permission(self):
        schema=public_controls(config(43))["inspection"]
        valid="若同一处 Sn 的 box_count 已判断返回且少于3时，读取该处 Dn 的 asset id；否则禁止判读该照片"
        self.assertEqual(verified(valid,schema),"expression")
        for bad in ("box_count 不少于3","box_count 不超过3","box_count小于３或故障",
                    "整排合计box_count小于3","首个box_count小于3","box_count小于3前不得拍照",
                    "box_count<3 and no other requirement","box_count<30","box_count< 3 0",
                    valid+"后提前飞",valid.replace("读取","接近"),valid.replace("asset id","other field"),
                    valid.replace("禁止","应"),valid.replace("Sn","S1"),valid.replace("Dn","D2"),
                    valid.replace("少于","不少于"),valid.replace("3","4")):
            self.assertIsNone(verified(bad,schema),bad)

    def test_ordinary_offer_is_explicit_and_never_rewritten(self):
        with TemporaryDirectory() as directory:
            cfg,_,r=make(Path(directory),43)
            work=dict(coverage="all",detail_if=dict(field="box_count",op="lt",value=3),finish="H")
            msg=dict(work=work,action=dict(type="move",goal="S2"))
            check=lambda response:bind_relation(r,response,cfg["instruction"],typed=True)
            self.assertEqual(check(msg)[0].next({}),("S2",))
            self.assertIsInstance(msg["work"]["detail_if"],dict)
            self.assertIsNone(check(dict(action=msg["action"],reason="box_count<3")))
            for changes in (dict(coverage="one"),dict(detail_if=None),dict(detail_if="box_count<4"),
                            dict(on_read="cancel"),dict(detail_if={"op":"lt","field":"box_count","value":True})):
                self.assertIsNone(check(dict(msg,work=dict(work,**changes))))
            legacy=dict(sweep=["S2"],detail_if=r.inspection.rule,finish="H")
            self.assertIsNone(check(dict(msg,work=legacy)))

class NextWait(TestCase):
    def setUp(self):
        from test_flexed_v8_timing_protocol import proposal,clock
        from research.flexed_v8.paired_choice import Window
        from research.flexed_v8.conditional_choice import Calendar
        from research.flexed_v8.task_constraints import partial_plan
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg,opts,robot=make(Path(tmp.name),39,history=clock("asset_id",[1]*6,6))
        self.schema=robot.inspection
        self.plan=partial_plan(robot,proposal(self.schema),cfg["instruction"])
        self.opt=opts["policy"]
        self.cal=Calendar(self.plan,self.schema,Window("S1",700,225,12,True),robot.costs,self.opt,0.)

    def test_no_credit_for_optional_or_prohibited_legs(self):
        cal=self.cal
        a=(("S1",),("D1",),("S2",))
        b=(("S1",),("S2",),("D2",))
        self.assertFalse(cal.guaranteed([b]))
        self.assertFalse(cal.guaranteed([a,a[:2]]))
        self.assertFalse(cal.guaranteed([a,a[:2]+(("S3",),)]))
        after=cal.guaranteed([a,b])
        self.assertEqual(after,{("D1",):"S2"})
        self.assertEqual(cal.transferable("S1",{"S2"},a[1:],after),0.)
        self.assertEqual(cal.transferable("S2",{"D1"},a[1:],after),0.)
        self.assertGreater(cal.transferable("S1",set(),a[1:],after),0.)
        self.assertLessEqual(cal.transferable("S1",set(),a[1:],after),6.)
        cal.options=dict(cal.options,disable_forward=True)
        self.assertEqual(cal.transferable("S1",set(),a[1:],after),0.)

    def test_no_opportunity_if_service_unsupported(self):
        cal=self.cal
        cal.costs.prior["two_views"]=[]
        a=(("S1",),("D1",),("S2",))
        self.assertEqual(cal.transferable("S1",set(),a[1:],cal.guaranteed([a])),0.)

    def test_panel_falsification_never_learns_from_unreleased_or_unknown(self):
        from research.flexed_v8.conditional_choice import update_joint
        from research.flexed_v8.experience import Sample
        history=[dict(field="box_count",n=4,block=str(i),duration=i+1,
                      outcome=[2]*v+[4]*(4-v),status="complete")
                 for i,v in enumerate((0,0,2,2,3,4))]
        base=[Sample("a","1",7.,(2,)),Sample("b","2",2.,(4,)),Sample("c","3",45.,(),"censored")]
        groups={"empirical":base,"draw":[base[0],base[1],base[1],base[2]]}
        def update(facts,enabled=True):
            return update_joint(groups,self.plan,self.schema,("S2",),facts,"box_count",
                                history+history+history,dict(self.opt,observed_rate=enabled))
        self.assertEqual(update({}),(groups,{}))
        self.assertEqual(update(dict(S1=None)),(groups,{}))
        self.assertEqual(update(dict(S1=True),False),(groups,{}))
        adjusted,note=update(dict(S1=True))
        self.assertEqual(note["rate_update"],"updated")
        self.assertEqual(note["rate"]["layouts"],len(history))
        for key,seq in adjusted.items():
            self.assertEqual(seq[-1],base[-1])
            self.assertAlmostEqual(sum(r.weight for r in seq),len(groups[key]))
            self.assertGreater(seq[0].weight,1.)
            self.assertEqual([replace(r,weight=1.) for r in seq],groups[key])

    def test_only_the_written_part_of_next_wait_is_transferable(self):
        cal=self.cal
        cal.options=dict(cal.options,require_write=True)
        cal.costs.prior["two_views"]=[dict(row,duration=6.,write_s=5.)
                                           for row in cal.costs.prior["two_views"]]
        a=(("S1",),("D1",),("S2",))
        self.assertEqual(cal.transferable("S1",set(),a[1:],cal.guaranteed([a])),1.)
        self.assertEqual(cal.service(("D1",)),6.)

    def test_known_aggregate_bits_distinguish_successors_only_after_barrier(self):
        cal=self.cal
        order=("S1","S2","S3","S4")
        cal.plan=replace(cal.plan,collective=True)
        tags=[dict(zip(order,r)) for r in ((True,True,False,False),(True,False,True,False))]
        raw=[(order,("D1",),("D2",)),(order,("D1",),("D3",))]
        self.assertFalse(cal.guaranteed(raw))
        visible=[cal.visible_after(w,r) for w,r in zip(tags,raw)]
        links=cal.by_receipt(raw,visible)
        self.assertEqual([links[k][("D1",)] for k in visible],["D2","D3"])
        early=[(("S1",),("S2",),("S3",),("S4",))+r[1:] for r in raw]
        self.assertEqual([cal.visible_after(w,r) for w,r in zip(tags,early)],[(),()])

    def test_condition_on_written_keeps_later_outages(self):
        from research.flexed_v8.conditional_choice import support
        from test_flexed_v8_timing_protocol import clock
        rows=[dict(r,write_s=1.) for r in clock("box_count",[2,1,4,3,2,4],6.)]
        rows+=[dict(rows[0],status="timeout",duration=45.,outcome=[],write_s=t) for t in (None,2.)]
        def run(age):
            return support(self.plan,{},("S1",),"box_count",rows,age,dict(self.opt,require_write=True))
        sample,info=run(1.)
        self.assertEqual(info["age_from"],"local-write")
        self.assertEqual(sum(v.status=="censored" for v in sample["empirical"]),1)
        self.assertEqual({v.duration for v in sample["empirical"]},{5.,43.})
        self.assertFalse(run(5.)[0])
        self.assertEqual(run(44.)[1]["censored"],1)


class Signal(TestCase):
    def test_reserved_attempt_is_insufficient_even_after_connect(self):
        from time import monotonic
        from research.flexed_v8.material_execution import WrittenDispatch
        gate=WrittenDispatch()
        self.assertFalse(gate.wait(0))
        clock={}
        begin=monotonic()
        gate.on_reservation(begin,lambda:clock.get("submitted"))
        for label in ("connecting","tcp","tls"):
            clock[label]=monotonic()
            self.assertFalse(gate.wait(0))
        for stamp in (None,begin-1,begin+200,float("nan"),"true"):
            clock["submitted"]=stamp
            self.assertFalse(gate.is_set())
        clock["submitted"]=monotonic()
        self.assertTrue(gate.wait(.01))
        self.assertEqual(gate.sent_at,begin)
        self.assertEqual(gate.written_at,clock["submitted"])
        with self.assertRaises(ValueError):
            gate.on_reservation(begin,lambda:begin)

    def test_single_attached_read_and_no_write_if_connection_fails(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from time import monotonic
        import sys
        from scripts.flexed_v8_online import RobotModel
        from experiments.flexible_execution.request_budget import RequestBudget
        from research.flexed_v8.material_execution import WrittenDispatch
        with patch.object(sys,"path",[str(Path("bridge").resolve()),*sys.path]):
            from uav_bridge import responses_transport as transport
        for connected in (False,True):
            with TemporaryDirectory() as room:
                p=Path(room)
                stub=SimpleNamespace(is_model_available=lambda _:True,get_access_token=lambda:None)
                client=RobotModel(p/"clock",timeout=1,effort="medium",credential_store=stub,
                                  request_budget=RequestBudget(p/"uses",1),experiment="flexed-v8-simulation")
                gate=WrittenDispatch()
                client.dispatch_signal=gate
                def local(**values):
                    values["before_dispatch"]()
                    self.assertEqual(client.calls,1)
                    self.assertFalse(gate.is_set())
                    if not connected:
                        raise TimeoutError()
                    values["simulation_clock"]["submitted"]=monotonic()
                    self.assertTrue(gate.is_set())
                    return {"ok":True}
                with patch.object(transport,"request_labeled_image_response",side_effect=local):
                    def test():
                        return client.request("test",{},[dict(label="test",data=b"pixels")])
                    if connected:
                        self.assertTrue(test()["ok"])
                    else:
                        with self.assertRaises(TimeoutError):
                            test()
                        self.assertFalse(gate.wait(0))
                    self.assertEqual(client.calls,1)

class RegisteredTiming(TestCase):
    def test_local_clock_binds_to_four_new_public_scopes(self):
        from scripts.flexed_v8_material_protocol import STRUCTURED_GROUPS,controls,trial
        for n in STRUCTURED_GROUPS:
            cfg=trial(n)
            policy=controls(cfg)["policy"]
            self.assertTrue(all(policy[k] for k in ("protect_next_wait","typed_guards","require_write")))
            self.assertFalse(policy.get("observed_rate"))
            self.assertNotIn("id",policy)
            self.assertNotIn("seed",policy)
            self.assertEqual(config(n),cfg)
            with self.assertRaises(ValueError):
                controls(dict(cfg,local_photography=not cfg["local_photography"]))
        for n in (39,42,43,46):
            self.assertFalse(controls(trial(n))["policy"].get("require_write"))

    def test_no_motion_signal_on_unsent_attempt(self):
        from types import SimpleNamespace
        from research.flexed_v8.material_execution import WrittenDispatch
        from scripts.flexed_v8_material_ablation import Delivery
        env=SimpleNamespace(now=0.,upload=None)
        signal=WrittenDispatch()
        task=Delivery(SimpleNamespace(calls=0,env=env,slot=lambda:45.,dispatch_signal=signal),
                      lambda:self.fail("No reply was received"))
        self.assertTrue(task.done())
        self.assertFalse(signal.wait(0))
        with self.assertRaises(TimeoutError):
            task.result()

    def test_written_submission_in_same_loop_when_prior_available(self):
        from scripts.flexed_v8_material_ablation import run
        from scripts.flexed_v8_material_protocol import STRUCTURED_GROUPS,trial,history_path
        from research.flexed_v8.referee import read
        for n in STRUCTURED_GROUPS:
            cfg=trial(n)
            prior=history_path(cfg)
            if not prior.is_file() or not Path(cfg["history"]).is_file():
                self.skipTest("Local frozen timestamps unavailable")
            history=dict(read(cfg["history"]),two_views=read(prior))
            bits=(False,True,False,False)
            now=run(n,bits,5.,"full",history,upload=1.2)
            late=run(n,bits,5.,"full",history,upload=5.)
            self.assertEqual(now["calls"],late["calls"])
            self.assertEqual(late["P"]+late["G"],0)
            self.assertGreater(now["P"]+now["G"],0)
            if n==49:
                self.assertEqual(now["P"],0)
