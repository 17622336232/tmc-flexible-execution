"""No network. Roles, evidence chains, and failure handling."""
from hashlib import sha256
from itertools import product
from types import SimpleNamespace
from unittest import TestCase,skipUnless

from scripts.flexed_v8_joint_clocks import contrast,pooled
from scripts.flexed_v8_joint_protocol import BASE,trial,study
from scripts.flexed_v8_material_protocol import controls
from scripts.flexed_v8_receipt_chain import admitted
from scripts.flexed_v8_sensor_projection import packet,project
from scripts.flexed_v8_sensor_report import parse
from scripts.flexed_v8_sensor_trial import planned
from scripts.flexed_v8_settled_service import settled


def make():
    target=controls(study(76))["inspection"]
    r=SimpleNamespace(inspection=target,epoch="dev",fresh=lambda:True,
                      flight=SimpleNamespace(goals={"S1":1,"D1":1}),
                      ledger=SimpleNamespace(violations=[],conflict=set(),permits=lambda k:k=="S1"),
                      timing_scope=SimpleNamespace(combine=True,applies=lambda t,r:t=="authorized"))
    job=dict(view="S1",object_id="S1",field="box_count",image_id="onboard_0002")
    full=dict(authorized_task="authorized",current_image_id=job["image_id"],question_photos=[job],
              records=[{"prior_only":1}],view_history=[{"old":1}],geometry=dict(station="S1"),
              scene_conditions={"info":"not required"},recent_actions=[1])
    show={job["image_id"]:dict(key="S1",epoch="dev",sha256=sha256(b"real").hexdigest())}
    return r,full,show,[dict(data=b"real")]


class CommonReadout(TestCase):
    def test_local_authority_only(self):
        r,data,shown,images=make()
        prompt,out,proof=project(r,data,shown,images)
        self.assertNotIn("authorized",prompt)
        self.assertIn("box_count",prompt)
        self.assertNotEqual(proof["external_digest"],proof["local_digest"])
        self.assertTrue({"recent_actions","scene_conditions","records","authorized_task"}.isdisjoint(out))
        self.assertEqual(out["question_photos"],data["question_photos"])
        self.assertEqual(proof["width"],1)
        self.assertIn("records",data)
        r.ledger.permits=lambda k:False
        self.assertRaises(ValueError,project,r,data,shown,images)

    def test_rejected_attachment(self):
        for mutation in ("wrong_field","epoch","location","scope","pixels","conflict","not_authorized"):
            r,data,shown,images=make()
            if mutation=="wrong_field":
                data["question_photos"][0]["field"]="asset_id"
            if mutation=="epoch":
                shown["onboard_0002"]["epoch"]="new"
            if mutation=="location":
                data["geometry"]["station"]="S2"
            if mutation=="scope":
                data["authorized_task"]="replaced"
            if mutation=="pixels":
                images[0]["data"]=b"replaced"
            if mutation=="conflict":
                r.ledger.conflict.add("S1")
            if mutation=="not_authorized":
                q=data["question_photos"][0]
                q.update(view="D1",field="asset_id",object_id="D1")
                shown["onboard_0002"]["key"]="D1"
                data["geometry"]["station"]="D1"
            with self.subTest(reason=mutation),self.assertRaises(ValueError):
                project(r,data,shown,images)

    def test_no_implicit_boolean_or_identity(self):
        r,data,shown,images=make()
        _,out,_=project(r,data,shown,images)
        job=dict(input=out)
        valid=dict(object_id="S1",evidence_image_id="onboard_0002",facts={"box_count":1})
        for rows,reason in [([],"missing"),([valid],"complete"),([valid,valid],"source"),
                            ([dict(valid,evidence_image_id="onboard_0001")],"source"),
                            ([dict(valid,facts={"box_count":True})],"type"),
                            ([dict(valid,action="stop")],"schema")]:
            self.assertEqual(parse(job,dict(records=rows),r.inspection)[1],reason)
        for key in ("stop","status","next_action","pending","未完成"):
            self.assertEqual(parse(job,dict(records=[valid],**{key:1}),r.inspection),({},"envelope"))
        self.assertRaises(ValueError,packet,controls(study(79))["inspection"],data["question_photos"])

    def test_stages_cannot_steal_reservations(self):
        self.assertEqual([len(planned(k)) for k in (0,9,10,21,22,36,37,51,52)],[0,0,1,1,2,2,3,3,4])


class SensitiveClocks(TestCase):
    def test_common_roles_not_two_independent_optimistic_clocks(self):
        ref=(8.,dict(X=(2.,4.,8.),Y=(1.,1.,4.)),set())
        candidate=(7.,dict(X=(5.,6.,8.),Y=(1.,3.,2.)),set())
        all_d=[1+sum(ref[1][k][i]-candidate[1][k][i] for k,i in zip(("X","Y"),indices))
               for indices in product(range(3),repeat=2)]
        res=contrast(ref,candidate)
        self.assertEqual((min(all_d),max(all_d)),(res["low_s"],res["high_s"]))
        self.assertEqual(contrast(pooled([ref,ref]),ref)["high_s"],0)
        self.assertEqual(contrast((0.,{},{"X"}),ref)["middle_s"],"")


class IsolatedOverload(TestCase):
    def test_quota_cannot_become_transient(self):
        from experiments.task_attack.model import EXTERNAL_RESPONSE_CODES
        cfg=study(78)
        error=dict(type="TransportError",code="server_is_overloaded",status=200)
        g=dict(strict=False,restricted_s=720,sends=2,failures=["server_is_overloaded","failed-request"])
        payload=dict(dispatched_monotonic_seconds=100.,return_monotonic_seconds=104.,
                     effective_timeout_seconds=45.)
        a=dict(payload,output=dict(action="read"),dispatched_monotonic_seconds=90.,
               return_monotonic_seconds=98.)
        b=dict(payload,error=error,service_phase_seconds=dict(open=.01,headers=2.,event=3.),
               connection_phase_seconds=dict(submitted=1.))
        result=dict(error=error)
        self.assertTrue(settled(result,[a,b],g,cfg))
        self.assertFalse(settled(dict(result,external="limit"),[a,b],g,cfg))
        self.assertFalse(settled(result,[a,dict(b,output={})],g,cfg))
        self.assertFalse(settled(result,[a,dict(b,service_phase_seconds=dict(b["service_phase_seconds"],first_text=3.1))],g,cfg))
        for code in EXTERNAL_RESPONSE_CODES:
            wrong=dict(error,code=code)
            self.assertFalse(settled(dict(error=wrong),[a,dict(b,error=wrong)],g,cfg))


@skipUnless((BASE/"row-cross76/original/digests.json").is_file(),"Historical receipts are private")
class CorrectUse(TestCase):
    def test_earlier_rejected_statement_never_given_credit(self):
        for n,m,key,actual in [(75,"srdrone","S1",5),(75,"typefly","S2",4),(76,"srdrone","S3",5)]:
            cfg=trial(n)
            answers,check=admitted(BASE/cfg["id"]/m,cfg)
            self.assertTrue(check["receipt_chain"])
            self.assertGreater(check["rebound_readings"],0)
            self.assertEqual(answers[key],actual)
