"""Sanitized regression cases. No files from the private run directory needed."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from types import SimpleNamespace
import json

from scripts import flexed_v8_cross_version as actual
from scripts import flexed_v8_clock_probe as service
from scripts import flexed_v8_slot_series as journal
from scripts import flexed_v8_slot_controls as controls
from scripts import flexed_v8_receipt_compression as compression
from scripts import flexed_v8_window_bound as later


def fixture(width):
    jobs = [{}]
    receipts = {}
    for i in range(0,4,width):
        names = service.source.PREFIX[i:i+width]
        group = [dict(object_id=k,view=k,field="value",image_id="frame-"+k) for k in names]
        answer = [dict(object_id=p["view"],evidence_image_id=p["image_id"],facts={"value":0})
                  for p in group]
        receipts[len(jobs)+1] = names
        jobs.append(dict(dispatched_monotonic_seconds=10+i,return_monotonic_seconds=14+i,
                    connection_phase_seconds={"submitted":1},instructions_sha256="common",
                    input=dict(question_photos=group,current_image_id=group[-1]["image_id"],
                               recent_images=group[:-1]), image_sha256=list(names),
                    output=dict(records=answer)))
    return jobs, receipts


class Archive(TestCase):
    def test_complete_history_separated_by_version(self):
        report = actual.derive()
        self.assertEqual(len(report["STAGES"]),12)
        self.assertEqual(sum(r["attempts"] for r in report["STAGES"]),341)
        self.assertEqual(sum(r["positions"] for r in report["STAGES"]),68)
        self.assertEqual(len(report["PAIRS"]),51)
        rows = report["ADVANCES"]
        self.assertEqual([sum(x[k] for x in rows) for k in
                         ("local_shutters","local_adopted","next_legs","next_adopted")], [7,0,26,22])
        for r in report["PAIRS"]:
            if not r["both"]:
                self.assertIsNone(r["wait_s"])
                self.assertIsNone(r["win_real"])

    def test_cannot_drop_the_failure(self):
        batch, version, first, names = actual.VERSIONS[-1]
        def check(records):
            return list(actual.collect(records,version,first,names))
        rows = actual.table(batch)
        self.assertEqual(len(check(rows)),3)
        for seq in (rows[:-1],rows+rows[:1]):
            self.assertRaises(ValueError,check,seq)
        failed = next(row for row in rows if row["passed"]=="False")
        failed["restricted_s"]=failed["elapsed_s"]
        self.assertRaises(ValueError,check,rows)

    def test_provenance_and_sensor_width(self):
        one, proofs = fixture(1)
        full, confirmations = fixture(4)
        key, slow = service.source.match(one,proofs)
        kind, fast = service.source.match(full,confirmations)
        self.assertEqual((key,kind),("single","four"))
        self.assertEqual(slow[:3],fast[:3])
        full[1]["input"]["recent_images"].reverse()
        self.assertEqual(service.source.match(full,confirmations)[0],"changed-attachments")
        one[1]["output"]["records"][0]["evidence_image_id"]="wrong"
        self.assertEqual(service.source.match(one,proofs)[0],"wrong-source")

    def test_different_question_or_submission(self):
        rows,proofs = fixture(1)
        rows[2]["instructions_sha256"]="different"
        self.assertEqual(service.source.match(rows,proofs)[0],"mixed-roles")
        rows[1]["connection_phase_seconds"]={}
        self.assertEqual(service.source.match(rows,proofs)[0],"unreturned")
        rows[1]["connection_phase_seconds"]={"submitted":12}
        self.assertRaises(ValueError,service.source.match,rows,proofs)

    def test_only_the_declared_request_slows(self):
        seq = [(x,) for x in service.source.PREFIX]+[("D2",),("D3",)]
        for tag,targets in (("first",{0}),("fourth",{3}),("follow",{4}),("repeated",set(range(4)))):
            for i, group in enumerate(seq):
                d,u,h = service.clock(tag,83,group,seq[:i])
                d0,u0,_ = service.clock("ordinary",83,group,seq[:i])
                self.assertEqual((u,h),(u0,int(i in targets)))
                self.assertAlmostEqual(d,d0+h*4.75)
        self.assertRaises(ValueError,service.clock,"first",83,("S1","D2"),[])
        restore = controls.no_foreign(lambda phase,*a:phase)
        self.assertEqual(restore("test",83,["S2"],[["S1"],["D1"]]),"ordinary")
        self.assertEqual(restore("test",83,["S2"],[["S1"]]),"test")

    def test_partial_resume_tamper_and_external_request(self):
        job = (84,"1000","0100","ordinary","test")
        data = dict(zip(("task","mask","fixture","phase","arm"),job),actual_requests=0)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"log"
            def write(record):
                path.write_text(json.dumps(dict(record,chain=journal.checksum("v",record)))+"\n")
            write(data)
            self.assertEqual(journal.verify(path,[job,job[:-1]+("next",)],"v")[0],[data])
            self.assertRaises(ValueError,journal.verify,path,[job,job],"v")
            self.assertRaises(ValueError,journal.verify,path,[job],"new")
            self.assertRaises(ValueError,journal.verify,path,[],"v")
            write(dict(data,actual_requests=1))
            self.assertRaises(ValueError,journal.verify,path,[job],"v")


class Receipts(TestCase):
    def test_timing_requires_a_real_bound_answer(self):
        v = compression.Receipt("S1","f",1.,2.,4.)
        book = SimpleNamespace(rows={"S1":{"evidence_image_id":"f"}},facts={"S1":False})
        self.assertFalse(v.visible(3.9,book))
        self.assertTrue(v.visible(4.,book))
        book.rows["S1"]["evidence_image_id"]="bad"
        self.assertFalse(v.visible(8.,book))

    def test_merged_question_cannot_skip_an_earlier_duty(self):
        family = ("S2","S3","S4")
        before = tuple((k,) for k in family)
        valid = SimpleNamespace(active_bits=lambda _: (0,1),
                      route=lambda f,b,d:before+(("D2",),)*b)
        proposed = SimpleNamespace(route=lambda f,b,d:(family,)+(("D2",),)*b)
        self.assertTrue(compression.equal_suffix(valid,proposed,{},True,family))
        valid.route=lambda f,b,d:before[:1]+(("D2",),)*b+before[1:]
        self.assertIsNone(compression.equal_suffix(valid,proposed,{},True,family))

    def test_location_credit_conditioned_on_access(self):
        history = [(str(i),(False,False,False,True)) for i in range(4)]
        def weight(h,**kw):
            return later.frequency(h,4,(False,),all_at_once=False,always_open=False,**kw)
        self.assertEqual(weight(history,after_exposure=False)[0],.2)
        self.assertEqual(weight(history,after_exposure=True)[0],1.)
        self.assertEqual(weight(history[:-1],after_exposure=False)[1],"sparse")
        self.assertRaises(ValueError,weight,history*2,after_exposure=False)
