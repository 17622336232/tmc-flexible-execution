"""All projected clocks are synthetic here. Each real layout still gets one vote."""
from dataclasses import replace
from itertools import combinations,product
from unittest import TestCase
from research.flexed_v8.mobile import Costs
from research.flexed_v8.frontier_batches import plans,forecast,catalogue,propose
from research.flexed_v8.role_timing import amount,clock_source,indices,timeline
from research.flexed_v8.survey_reserve import compile_load,load,packets
from scripts.flexed_v8_sweep_lab import trial
from test_flexed_v8_packet_risk import mixed,deadline
from test_flexed_v8_role_timing import S,POSES,OPT


OPTIONS=dict(OPT,symmetric_packets=True,ordered_services=True,transfer_ordered_clocks=True)


class Clocks(TestCase):
    def test_all_ordered_partitions_match_event_simulator(self):
        for n in range(2,7):
            legs=[2.63+j*.4 for j in range(n-1)]
            for w in plans(n):
                for last in (1.,5.,11.71):
                    for delay in (.33,1.4):
                        clock={2:5.1,3:8.099}
                        for single in (list(range(1,n+1)),[11.45-1.58*j for j in range(n)]):
                            def service(i,k):
                                if k==1:
                                    return single[sum(w[:i])]
                                return last if k==3 and i==len(w)-1 else clock[k]
                            val=forecast(w,legs,[delay]*n,service)
                            self.assertAlmostEqual(amount(timeline(w,legs,delay,clock,last),single),
                                val["seconds"],places=11)

    def test_keep_both_endpoints_without_creating_support(self):
        self.assertEqual([len(indices(n,6)) for n in (3,4,5,6)],[4,6,4,1])
        h=mixed()
        state=replace(S,order=S.order[:5])
        def choose(opt=OPTIONS):
            return propose(state,Costs(POSES,h),opt,"flexed",True)
        self.assertFalse(choose(dict(OPTIONS,transfer_ordered_clocks=False))["estimates"])
        initial=choose()
        self.assertEqual(len(initial["estimates"]),12)
        self.assertTrue(all(v["projections"]==4 and v["orders"]==4 and v["source_episodes"]==4
                            for v in initial["estimates"]))
        for row in h["ordered_fronts"]:
            row.update(group="same")
        self.assertFalse(choose()["estimates"])

    def test_no_transfer_for_incompatible_physical_interface(self):
        h=mixed()
        state=replace(S,order=S.order[:4])
        self.assertEqual(clock_source(state,Costs(POSES,h),OPTIONS),6)
        bad=dict(POSES,S3=dict(POSES["S3"],x=0.3))
        self.assertEqual(clock_source(state,Costs(bad,h),OPTIONS),4)
        self.assertEqual(clock_source(replace(state,facts={"S1":False},at="S2"),
                                     Costs(POSES,h),OPTIONS),4)
        self.assertFalse(propose(state,Costs(POSES,h),OPTIONS,"flexed",False)["proof"]["ok"])
        self.assertEqual(propose(replace(state,sends=1),Costs(POSES,h),OPTIONS,"flexed",True)["why"],
                         "joint-budget")

    def test_distributions_change_the_action_at_the_same_front(self):
        state=replace(S,order=S.order[:5])
        h=mixed()
        def run():
            return propose(state,Costs(POSES,h),OPTIONS,"flexed",True)
        for row in h["ordered_fronts"]:
            row.update(duration=[12.]*6)
        self.assertEqual(run()["selected"],"combine")
        for row in h["ordered_fronts"]:
            row.update(duration=[3.]*6)
        self.assertEqual(run()["selected"],"single")
        for row in h["ordered_fronts"]:
            row.update(duration=[12.]*6)
        for k in ("adjacent_surveys","triple_surveys"):
            deadline(h[k][-1])
        self.assertTrue(all(v["risk_delta"]>0. for v in run()["estimates"]))
        self.assertEqual(run()["selected"],"single")

    def test_no_candidate_relies_on_empty_unseen_positions(self):
        for n in (3,4,5):
            for mode in ("flexed","without-history"):
                q=trial(mixed(),(False,)*(n-1)+(True,),method=mode,**OPTIONS)
                self.assertTrue(q["complete"])
                self.assertEqual(q["records"],n+1)
                self.assertEqual(q["order"][-1],"H")
                self.assertTrue(all(int(k[1:])<=n for group in q["questions"] for k in group))


class ReturnCapacity(TestCase):
    def test_locally_tabulated_repair_against_direct_enumeration(self):
        for n in (3,4,5,6):
            for order in (S.order[:n],S.order[:n][::-1]):
                for lost,buffered,separate in product((0,1),(False,True),(False,True)):
                    sent=bool(lost) and not separate
                    s=replace(S,order=order,at=order[lost+int(sent)],age=.75 if sent else 0.)
                    unread=order[:lost]
                    forward=order[lost:]
                    schedule=tuple((k,) for k in forward) if separate else packets(forward)
                    cost=compile_load(s,OPTIONS,forward,sent,unread,buffered,schedule)
                    for flags in product((True,False),repeat=n):
                        quote=cost(flags)
                        for j in range(4-lost):
                            for extra in combinations(forward,j):
                                missing=unread+extra
                                self.assertEqual(quote(missing),load(s,OPTIONS,forward,sent,flags,missing,
                                    unread,buffered=buffered,separate=separate))
class SettledController(TestCase):
    def test_strict_failure_kept_when_a_different_turn_recovered(self):
        from copy import deepcopy
        from scripts.flexed_v8_mobile_resume import completed_replan,admissible
        a=dict(method="typefly",report=dict(outcome="accepted"))
        g=dict(method="typefly",strict=False,return_home=True,required=6,delivered=6,sends=3,
               failures=["failed-request"],evidence={"D2":dict(call=3)})
        plan=dict(instructions_sha256="plan",output={"program":"different"})
        timeout=dict(instructions_sha256="read",input=dict(question_photos=[dict(view="D2")]),
                dispatched_monotonic_seconds=10.,return_monotonic_seconds=55.,effective_timeout_seconds=45.,
                service_phase_seconds={"open":.002},error=dict(type="TransportError",status=None,code="timeout"))
        rows=[plan,timeout,dict(plan,dispatched_monotonic_seconds=56.,input=dict(last_tool_feedback="failed"))]
        self.assertEqual(completed_replan(a,g,rows,45.),2)
        self.assertFalse(g["strict"])
        self.assertFalse(admissible([2,3],"x","x"))
        self.assertTrue(admissible([2,5],"x","x"))
        for attr in (dict(external=True),dict(error=timeout["error"]),dict(method="other"),dict(report={})):
            self.assertIsNone(completed_replan(dict(a,**attr),g,rows,45.))
        for change in (dict(failures=["failed-request","wrong:D2"]),dict(strict=True),dict(return_home=False),
                       dict(delivered=4),dict(evidence={"D2":dict(call=1)})):
            self.assertIsNone(completed_replan(a,dict(g,**change),rows,45.))
        for j,attr in [(1,dict(error=dict(timeout["error"],status=429))),
                       (1,dict(error=dict(timeout["error"],code="insufficient_quota"))),
                       (1,dict(service_phase_seconds=dict(open=.001,headers=.5))),
                       (1,dict(output={"partial":True})),(1,dict(return_monotonic_seconds=53.)),
                       (2,dict(instructions_sha256="read")),(2,dict(input=timeout["input"])),
                       (2,dict(dispatched_monotonic_seconds=54.)),(2,dict(error=timeout["error"]))]:
            changed=deepcopy(rows)
            changed[j].update(attr)
            self.assertIsNone(completed_replan(a,g,changed,45.))


class AfterFirst(TestCase):
    def test_sunk_clocks_cannot_change_remaining_value(self):
        from scripts.flexed_v8_stage_check import sensitivity
        rows=[dict(group="case%d"%j,credit=0.,duration=[7.,5.,6.,5.,6.,5.]) for j in range(4)]
        def price(w,first=6.,last=6.):
            return sensitivity(Costs(POSES,mixed()),OPTIONS,rows,w,first,last,2.,.04)
        later=price((2,2))
        self.assertEqual(later["from_site"],"S2")
        for v in rows:
            v["duration"][0]=28.
        self.assertEqual(later,price((2,2)))
        self.assertEqual(price((1,2,2))["from_site"],"S1")
        self.assertGreater(price((2,2),last=5.)["shared_s"],later["shared_s"])
        with self.assertRaises(ValueError):
            price((3,2))


class RoleTransfer(TestCase):
    def test_short_triple_does_not_imply_a_six_bay_return_instruction(self):
        from scripts.flexed_v8_role_history import terminal_roles
        rows=[dict(group=str(n),count=n,widths=[n-3,3],duration=[6.,n+1.]) for n in (4,5,6)]
        full,short=terminal_roles([*rows,dict(count=4,status="interrupted-start")])
        self.assertEqual([r["duration"] for r in full],[7.])
        self.assertEqual([(r["count"],r["duration"]) for r in short],[(4,5.),(5,6.)])
        for edit in (dict(count=6),dict(widths=[1,1,3]),dict(duration=[6.,float("nan")])):
            with self.assertRaises(ValueError):
                terminal_roles([dict(rows[1],**edit)])


class ConfirmedDeparture(TestCase):
    def simulate(self,change=None):
        from types import SimpleNamespace as NS
        from unittest.mock import Mock
        from scripts.flexed_v8_loop_contrast import await_confirmation
        old=dict(S1=False,S2=True,S3=False)
        intent=NS(order=("S1","S2","S3","S4"),on_owed=True)
        book=NS(facts=old,rows={},permits=lambda k:book.facts["S2"],offer=intent.order,
                outstanding=[NS(name="D2")],violations=[],conflict=[])
        seq=[]
        r=NS(active=lambda:"S4",ledger=book,flight=NS(motion=10.),single_leg=lambda k:True,
             fresh=lambda:True,intent=intent,execution_deadline_monotonic=float('inf'),motion_limit=240.,
             move=lambda site,single:seq.append(("move",site)),observe=lambda:seq.append(("photo","D2")),
             log=Mock())
        loop=NS(robot=r,held=None,step=5,model=NS(request_budget=NS(limit=14),calls=5))
        choice=dict(proof=dict(ok=True,seconds=200.,motion=70.,sends=4),selected="defer",target="D2")
        def finish():
            seq.append(("answer","S4"))
            book.facts=dict(old,S4=False)
            book.rows["S4"]=dict(evidence_image_id="onboard")
            result=dict(action=dict(type="move",goal="D2"))
            if change:
                change(loop,result)
            return result
        task=NS(done=lambda:False,result=finish)
        try:
            await_confirmation(loop,task,choice,dict(current_image_id="onboard"),intent,
                               "S4","D2",NS(is_set=lambda:True))
        finally:
            self.assertEqual(seq,[("answer","S4")] if change else
                    [("answer","S4"),("move","D2"),("photo","D2")])

    def test_motion_requires_confirmation_and_fresh_retained_permissions(self):
        self.simulate()
        for change in (lambda l,a:a["action"].update(goal="D1"),
                       lambda l,a:a["action"].update(immediate=True),
                       lambda l,a:l.robot.ledger.rows["S4"].update(evidence_image_id="other"),
                       lambda l,a:l.robot.ledger.facts.update(S2=False),
                       lambda l,a:l.robot.ledger.facts.update(D2="premature"),
                       lambda l,a:setattr(l.robot.ledger,"offer",()),
                       lambda l,a:setattr(l.robot.intent,"on_owed",False),
                       lambda l,a:setattr(l.model,"calls",13),
                       lambda l,a:setattr(l.robot.flight,"motion",175.)):
            with self.assertRaises(ValueError):
                self.simulate(change)

    def test_release_bound_never_prices_unobserved_outputs(self):
        from scripts.flexed_v8_loop_contrast import release_threshold
        jobs=[(6*i,6*i+5.,"model",i+1) for i in range(6)]
        body=[]
        for j in range(3):
            t=6+6*j
            site="S"+str(j+2)
            body.extend([(t,t+3,"move",site),(t+3,t+4,"photo",site)])
        def bound(key,when,trace=body):
            visits=[dict(step=j+2,origin="S"+str(j+1),target=k,move=when)
                    for j,k in enumerate(["S2","S3","S4",key])]
            return release_threshold(dict(supported=True,actions=visits),jobs,trace)
        self.assertEqual(bound("D2",24.5)["threshold_s"],6.5)
        for bad in (("D1",24.5),("D4",24.5),("D3",20.),("D2",24.5,body[:-1]),
                    ("D2",24.5,body+[(23.,24.,"photo","S4")])):
            with self.assertRaises(ValueError):
                bound(*bad)

class FixedFrontPacket(TestCase):
    def test_preserve_only_previously_known_records(self):
        from copy import deepcopy
        from scripts.flexed_v8_terminal_fronts import isolated_request
        views=[dict(image_id="pic%d"%k) for k in range(5)]
        packet=dict(view_history=views,recent_images=[views[0],*views[2:4]],current_image_id="pic4",
              pending_surveys=[dict(station="S%d"%i,image_id="pic%d"%i,field="cracked") for i in (2,3,4)],
              recent_actions=[dict(action=dict(type="move",goal=s)) for s in ("S1","S2")],
              geometry=dict(station="S4"),memory="",
              records=[dict(object_id="S1",facts=dict(cracked=False),evidence_image_id="pic1")])
        isolated_request(packet)
        for change in (lambda r:r["records"].append({"object_id":"S4"}),
                       lambda r:r["pending_surveys"][1].update(field="asset_id"),
                       lambda r:r["pending_surveys"][0].update(image_id="pic4"),
                       lambda r:r["records"][0]["facts"].update(cracked=None),
                       lambda r:r["records"][0].update(object_id="S2"),
                       lambda r:r["view_history"][1].update(image_id="pic2"),
                       lambda r:r.update(memory="later facts"),
                       lambda r:r.update(pending_recheck={"station":"S3"}),
                       lambda r:r["recent_actions"].append(dict(action=dict(type="observe")))):
            modified=deepcopy(packet)
            change(modified)
            with self.assertRaises(ValueError):
                isolated_request(modified)

    def test_registration_rejects_redirection_of_source(self):
        from scripts.flexed_v8_mobile_pairs import source_trial,BASE
        root=BASE/"example"
        self.assertEqual(source_trial(root,"row-dev06",{}),BASE/"row-dev06"/"flexed")
        for name,arm in (("../row-dev06","flexed"),("row-dev06","original"),("row-dev03","../flexed")):
            with self.assertRaises(ValueError):
                source_trial(root,arm,dict(ordinary_group=name,order=[arm]))
