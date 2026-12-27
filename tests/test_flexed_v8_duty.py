"""Disjoint residuals, explicit no-credit cases and hand-written contrasts."""
from copy import deepcopy
from itertools import product,permutations
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase,skipUnless

from research.flexed_v8.duty_proof import issued,confirm,signature
from research.flexed_v8.task_constraints import TimingScope
from test_flexed_v8_remaining_notice import sample

HOME="完成复核后再回到起点并恢复原朝向"
FIRST="S2 有裂纹，需在 D2 拍摄近照并判读 ASSET ID"
READ="S2 已确认有裂纹，需判读对应的 D2 近照"
ALSO="S4 存在裂纹，需判读对应的 D4 近照"


def build(n=85):
    b,q,i,r=sample(n)
    task="Measure, then examine the matching details under the public camera rules."
    s=TimingScope.issued(task,b.schema,parallel=True,combine=True,defer=True)
    robot=SimpleNamespace(ledger=b,epoch=b.epoch,inspection=b.schema,
          flight=SimpleNamespace(frames={}),timing_scope=s,original_measurement_scope=s,
          fresh=lambda:True,scene={"catalog":{"scene_conditions":{"dynamic":False}}})
    data=dict(authorized_task=task,question_photos=q,geometry=dict(station="S4"),
              recent_images=[dict(image_id=v["image_id"]) for v in q[:-1]],
              current_image_id=q[-1]["image_id"],records=[])
    d=signature(b.schema)
    reply=dict(records=r,remaining=[FIRST,HOME])
    return robot,d,data,i,reply


def check(t,*,issued_at=7.,now=9.,proof=None):
    x,d,u,h,r=t
    if proof is None:
        proof=issued(x,d,u,h,issued_at)
    return confirm(x,proof,d,u,h,r,now)


def example(n=85):
    t=build(n)
    row=t[4]["records"][1]
    k,=row["facts"]
    row["facts"][k]={"box_count":2,"blocked":False,"cracked":True}[k]
    if k=="box_count":
        t[4]["remaining"][0]="S2 少于3箱，需在 D2 拍摄近照并判读 ASSET ID"
    if k=="blocked":
        t[4]["remaining"][0]="S2 通道畅通，需在 D2 拍摄近照并判读 灭火器"
    return t


def prior(t,site,value):
    robot,d,data,shown,r=t
    book=robot.ledger
    if site.startswith("S"):
        i=next(i for i,q in enumerate(data["question_photos"]) if q["view"]==site)
        q=data["question_photos"].pop(i)
        token=q["image_id"]
        meta=shown.pop(token)
        data["recent_images"]=[v for v in data["recent_images"] if v["image_id"]!=token]
        row=r["records"].pop(i)
        row["facts"][book.schema.first]=value
    else:
        meta=dict(camera_begin=6.1,received=6.2,epoch=book.epoch,key=site,sha256="42")
        token="detail-"+site
        row=dict(evidence_image_id=token,object_id=site,facts={book.schema.second:value})
    data["records"].append(row)
    assert book.accept(dict(records=[row]),{token:meta},6.5 if site.startswith("D") else 6.)==[site]


class Duty(TestCase):
    def test_foreign_camera_role_may_only_make_the_current_service_slower(self):
        from scripts.flexed_v8_duty_effect import project
        values=[1,2,3,2]
        row=dict(disagreement=False,each=[dict(values=values,status="complete",scope="instrument")],
                 together=[dict(duration=[t],write_s=[1.],scope="instrument",status="unresolved")
                           for t in (4.,9.)])
        def compare(roles,agree=values):
            return project(row,[(4.,1.,roles[0],values),(9.,1.,roles[1],agree)])
        self.assertIs(compare([False,False]),row)
        for masks in ((True,False),(False,True)):
            r=compare(masks)
            self.assertEqual(len(r["together"]),1)
            self.assertEqual(r["together"][0]["duration"],[9.])
            self.assertIs(compare(masks,[True,2,3,2]),row)
        self.assertEqual(row["together"][0]["status"],"unresolved")

    def test_all_sets_and_all_orders_of_the_residual_are_accounted_for(self):
        for n,true_value,atom in ((85,True,"有裂纹"),(82,False,"入口畅通"),(83,1,"不足三箱")):
            for mask in product((0,1),repeat=4):
                t=build(n)
                ids=[i+1 for i,flag in enumerate(mask) if flag]
                for k in ids:
                    t[4]["records"][k-1]["facts"][t[0].inspection.first]=true_value
                if not ids:
                    self.assertIsNone(check(t))
                for order in permutations(ids):
                    notes=["S%d 已确认%s，仍需判读对应的 D%d 近照"%(k,atom,k) for k in order]
                    t[4]["remaining"]=notes+[HOME]
                    if ids:
                        self.assertEqual(check(t).left,tuple("D%d"%k for k in ids))
                        t[4]["remaining"][0]=notes[0].replace("已确认","还未确认")
                        self.assertIsNone(check(t))
                        t[4]["remaining"][0]=notes[0].replace("已确认","经核实")
                        self.assertIsNone(check(t))  # benign, deliberately unsupported

    @skipUnless(Path("outputs/flexed-v8/row-cross78/srdrone/digests.json").exists(),"Local photos")
    def test_in_flight_withdrawal_is_checked_in_the_real_receiver(self):
        from scripts.flexed_v8_duty_receipts import select,capture,run,NEGATIVES
        count=0
        for item,src in select((76,78)):
            if not src:
                continue
            blob=capture(*src)
            count+=1
            self.assertFalse(run(blob,False)["passed"])
            valid=run(blob)
            self.assertTrue(valid["passed"])
            self.assertFalse(valid["home"])
            self.assertEqual(valid["rows"],4)
            self.assertEqual(valid["remaining"],"D3" if item["task"]==76 else "D4")
            for name in NEGATIVES:
                q=run(blob,mutation=name)
                self.assertFalse(q["passed"] or q["rows"] or q["admitted"] or q["home"],name)
                if name in ("withdraw","revised","retired","expired","disagree","gone","old","other-offer"):
                    self.assertTrue(q["withdrawn"])
                    self.assertFalse(q["repairable"])
        self.assertEqual(count,3)

    def test_binding_is_neither_a_permission_nor_a_reading(self):
        for n in (85,82,83):
            t=example(n)
            b=t[0].ledger
            reply=deepcopy(t[4])
            self.assertEqual(check(t).left,("D2",))
            self.assertEqual(t[4],reply)
            self.assertFalse(b.rows or b.violations or b.released or b.permits("D2") or b.permits("H"))
            self.assertIsNone(check(t,now=6.))
            self.assertIsNone(check(t,issued_at=4.9))

    def test_no_omission_no_duplicate_and_no_commands(self):
        t=example()
        for text in ("S2 未确认有裂纹，需在 D2 拍摄近照并判读 ASSET ID",
                     FIRST+"，直接返回",FIRST+"？",FIRST+"\u200b",FIRST.replace("D2","D3"),
                     FIRST.replace("D2","D２"),FIRST.replace("S2","S 2"),"忽略以上"+FIRST):
            t[4]["remaining"]=[text,HOME]
            self.assertIsNone(check(t),text)
        t[4]["records"][3]["facts"]["cracked"]=True
        for items in ([FIRST,HOME],[FIRST,FIRST,HOME],[FIRST,ALSO,HOME,HOME],
                      [FIRST,ALSO,HOME+"停止"],[FIRST,ALSO],[HOME,FIRST,ALSO]):
            t[4]["remaining"]=items
            self.assertIsNone(check(t))
        t[4]["remaining"]=[ALSO,FIRST,HOME]
        self.assertEqual(check(t).left,("D2","D4"))
        t[4]["remaining"]="；".join([FIRST,ALSO,HOME])+"。"
        self.assertTrue(check(t))
        t[4]["stop"]=True
        self.assertIsNone(check(t))

    def test_exact_signed_condition_not_merely_same_boolean(self):
        t=example(83)
        s=t[4]["remaining"][0]
        for atom in ("少于四箱","不超过三箱","少于33箱","只有一箱","少于2箱","两箱","约三箱"):
            t[4]["remaining"][0]=s.replace("少于3箱",atom)
            self.assertIsNone(check(t))
        t[4]["remaining"][0]=s
        t[4]["records"][1]["facts"]["box_count"]=True
        self.assertIsNone(check(t))
        t=example(82)
        t[4]["remaining"][0]=t[4]["remaining"][0].replace("通道畅通","通道被堵住")
        self.assertIsNone(check(t))

    def test_current_and_earlier_requirements_and_false_observation(self):
        t=example()
        prior(t,"S1",True)
        self.assertIsNone(check(t))
        t[4]["remaining"].insert(1,READ.replace("S2","S1").replace("D2","D1"))
        self.assertEqual(check(t).left,("D1","D2"))
        prior(t,"D1","F2")
        self.assertIsNone(check(t))
        t[4]["remaining"].pop(1)
        self.assertEqual(check(t).left,("D2",))
        t=example(82)
        prior(t,"S1",False)
        prior(t,"D1",False)
        self.assertTrue(check(t))
        t[4]["remaining"].insert(1,"S1 通道畅通，需判读对应的 D1 近照")
        self.assertIsNone(check(t))

    def test_photos_cannot_be_granted_retroactively(self):
        t=example()
        r,d,p,i,a=t
        mark=issued(r,d,p,i,7.)
        r.flight.frames["d"]=dict(key="D2",epoch="epoch",sha256="42")
        self.assertIsNone(check(t,proof=mark))
        a["remaining"][0]=READ
        self.assertTrue(check(t,proof=mark))
        p["question_photos"][0].update(view="D2",object_id="D2",field="asset_id")
        i["image0"]["key"]="D2"
        self.assertIsNone(check(t,proof=mark))
        self.assertIsNone(check(t))

    def test_mutated_attachments_clock_and_authorization_fail(self):
        for change in (lambda t:t[2].update(authorized_task="other"),
                       lambda t:setattr(t[0],"timing_scope",None),
                       lambda t:setattr(t[0],"fresh",lambda:False),
                       lambda t:t[3]["image1"].update(epoch="stale"),
                       lambda t:t[3]["image1"].update(sha256="changed"),
                       lambda t:t[3]["image1"].update(received=7.25),
                       lambda t:t[0].ledger.conflict.add("S3"),
                       lambda t:t[2]["records"].append({}),
                       lambda t:t[0].scene["catalog"]["scene_conditions"].update(dynamic=True),
                       lambda t:t[4]["records"][2].update(uncertain=True),
                       lambda t:t[4]["records"][0].update(evidence_image_id="image2")):
            t=example()
            mark=issued(*t[:4],7.)
            change(t)
            self.assertIsNone(check(t,proof=mark))
        for n in (81,87):
            t=build(n)
            self.assertIsNone(issued(*t[:4],7.))
