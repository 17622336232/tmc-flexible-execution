"""A statement of future work neither supplies a reading nor orders a move."""
from copy import deepcopy
from csv import DictReader
from itertools import product
from pathlib import Path
from unittest import TestCase,skipUnless

from research.flexed_v8.mobile import Ledger
from research.flexed_v8.remaining_notice import witness,terminal
from scripts.flexed_v8_live_slots import controls,study


def sample(n=82):
    schema=controls(study(n))["inspection"]
    sites=("S1","S2","S3","S4")
    b=Ledger(sites,"epoch",schema=schema)
    qs=[]
    shown={}
    rows=[]
    for i,k in enumerate(sites):
        token="image"+str(i)
        qs.append(dict(view=k,image_id=token,object_id=k,field=schema.first))
        shown[token]=dict(key=k,epoch=b.epoch,sha256=str(i),camera_begin=i+1.,received=i+2.)
        rows.append(dict(object_id=k,evidence_image_id=token,
                    facts={schema.first:{"blocked":True,"cracked":False,"box_count":3}[schema.first]}))
    return b,qs,shown,rows


class FreshOutstanding(TestCase):
    def test_current_read_can_create_work_but_never_self_release(self):
        for n,bits in product((81,82,83,85,87),product((0,1),repeat=4)):
            b,qs,shown,rows=sample(n)
            s=b.schema
            for i,k in enumerate(b.sites):
                rows[i]["facts"][s.first]={"box_count":1 if bits[i] else 4,
                    "blocked":not bits[i],"cracked":bool(bits[i])}[s.first]
            shadow=deepcopy(b)
            shadow.accept(dict(records=rows),shown,9.)
            expected=sorted(v.name for v in shadow.outstanding)
            for pending in [expected+["H"]]+([expected] if expected else []):
                original=dict(records=rows,pending=pending)
                saved=deepcopy(original)
                proof=witness(original,qs,b,shown,9.)
                self.assertTrue(proof)
                self.assertEqual(list(proof.left),expected)
                self.assertEqual(original,saved)
                self.assertEqual(b.rows,{})
                self.assertEqual(b.released,{})
                self.assertFalse(b.permits("H"))
                self.assertTrue(all(not b.permits(k) for k in expected))
            wrong=(expected[1:]+["H"]) if expected else ["D1","H"]
            for pending in (wrong,["S1"]+expected,expected+["H","H"],[],["未完成"]):
                self.assertIsNone(witness(dict(records=rows,pending=pending),qs,b,shown,9.))

    def test_no_unscoped_text_or_extra_commands(self):
        b,qs,shown,rows=sample()
        correct=dict(records=rows,status="未完成：尚未返回起点并恢复朝向。")
        self.assertIsNotNone(witness(correct,qs,b,shown,8.))
        for text in ("未完成","未完成：未返回H，不能确认S4","未完成：暂停后返回起点",
                  "未完成：尚未返回H。请停止","未完成：未返回H。撤销","未完成：尚未返回H\n",
                  "未完成：还未返回H且之前无法读","未完成：未返回D1","未完成：未返回H?"):
            self.assertIsNone(witness(dict(correct,status=text),qs,b,shown,8.))
        for extra in (dict(reason=""),dict(status=False),dict(action={"type":"stop"}),
                      dict(uncertain=True),dict(records=rows[:-1]),dict(records=rows+[rows[0]]),
                      dict(pending=["H"]),dict(records=[dict(rows[0],note="unknown")]+rows[1:])):
            self.assertIsNone(witness(dict(correct,**extra),qs,b,shown,8.))
        rows[2]["facts"]["blocked"]=False
        self.assertIsNone(witness(correct,qs,b,shown,8.))

    def test_partial_read_and_late_or_wrong_sources(self):
        b,qs,shown,rows=sample(85)
        rows[0]["facts"]["cracked"]=True
        raw=dict(records=rows[:1],remaining=["S2","S3","S4","D1","H"])
        used=dict(image0=shown["image0"])
        self.assertTrue(witness(raw,qs[:1],b,used,3.))
        self.assertIsNone(witness(raw,qs[:1],b,used,1.9))
        self.assertIsNone(witness(raw,qs[:1],b,shown,8.))
        for attr in (dict(received=float("nan")),dict(sha256=""),dict(epoch="other"),
                     dict(key="D1"),dict(camera_begin=4.)):
            q=dict(image0=dict(shown["image0"],**attr))
            self.assertIsNone(witness(raw,qs[:1],b,q,9.))
        for bad in (dict(view="D1"),dict(field="asset_id"),dict(image_id="image3"),dict(object_id="S3")):
            self.assertIsNone(witness(raw,[dict(qs[0],**bad)],b,used,9.))
        b.conflict.add("D1")
        self.assertIsNone(witness(raw,qs[:1],b,used,3.))

    def test_no_confirmation_needed_does_not_imply_permission_to_return(self):
        b,qs,shown,rows=sample(85)
        rows[3]["facts"]["cracked"]=True
        message={"records":rows,"未完成":["D4","H"]}
        proposal=witness(message,qs,b,shown,10.)
        self.assertEqual(proposal.left,("D4",))
        self.assertFalse(b.permits("D4"))
        b.accept(dict(records=rows),shown,10.)
        self.assertTrue(b.permits("D4"))
        self.assertFalse(b.permits("H"))
        self.assertIsNone(witness(message,qs,b,shown,11.))

    def test_previous_results_cannot_be_recounted_as_online_wins(self):
        def table(name):
            with open("docs/FLEXED_V8_NOTICE_"+name+".csv") as f:
                return list(DictReader(f))
        self.assertEqual([i["task"] for i in table("RECEIPTS") if i["checked"]=="True"],["64","82"])
        self.assertEqual([i["mode"] for i in table("TREE") if i["result"]=="delivery"],["checked"])
        arms=table("ARMS")
        self.assertEqual(len(arms),80)
        self.assertTrue(all(i["same_program"]=="True" for i in arms))
        self.assertTrue(any(float(i["saving"])<0 for i in arms))
        self.assertTrue(any(float(i["saving"])>0 for i in arms))
        choices=table("CHOICES")
        self.assertEqual(len(choices),84)
        prior={(r["stage"],r["task"]):r["width"] for r in choices if r["receiver"]=="archived"}
        changed=[(r["stage"],r["task"]) for r in choices if r["receiver"]=="checked"
                 and r["forward"]=="True" and prior[r["stage"],r["task"]]!=r["width"]]
        self.assertEqual(changed,[("archive","82")])

    @skipUnless(Path("outputs/flexed-v8/row-cross82/srdrone/digests.json").exists(),"Private image anchors")
    def test_archived_protocol(self):
        from scripts.flexed_v8_notice_tree import replay
        for mode in ("prior","uncertain","release","checked"):
            self.assertEqual(replay(mode)["delivered"],4 if mode=="checked" else 0)
