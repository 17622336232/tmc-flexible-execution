"""Resource, revocation and attachment identity checks for multi-step custody."""
from csv import DictReader
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest import TestCase,skipUnless

from research.flexed_v8.conditional_choice import Prefix,reserve
from research.flexed_v8.paired_choice import Window
from research.flexed_v8.conditional_material import Source
from scripts.flexed_v8_field_protocol import study,controls
from scripts.flexed_v8_material_ablation import BodyClock
from scripts.flexed_v8_custody_budget import reference
from scripts.flexed_v8_custody_faults import fault
from scripts.flexed_v8_custody_control import execute,root
from scripts.flexed_v8_retained_record import history


def read_csv(name):
    with Path("docs/FLEXED_V8_CUSTODY_"+name+".csv").open() as f:
        return list(DictReader(f))


class Custody(TestCase):
    def test_loss_changes_joint_calendar(self):
        rules=controls(study(83))["policy"]
        geo=BodyClock(Path("."),"warehouse").goals
        q=Prefix("P+G",("D4","D2"),True)
        options=(("D2",),("D4","D2"))
        jobs={(("S4",),)+tuple((s,) for s in queue) for queue in options}
        x=Window("S4",400.,100.,5,True,True)
        old=reserve(jobs,x,geo,rules,q)
        secure=reserve(jobs,x,geo,dict(rules,keep_single=True),q)
        self.assertTrue(old["ok"])
        self.assertFalse(secure["ok"])
        self.assertEqual(tuple(secure[k] for k in ("seconds","motion","sends")),
                         reference(geo,rules,q.visits,options,2,preserve=False))
        adequate=replace(x,seconds=secure["seconds"],motion=secure["motion"])
        self.assertTrue(reserve(jobs,adequate,geo,dict(rules,cover_custody_loss=True),q)["ok"])
        self.assertFalse(reserve(jobs,replace(adequate,sends=4),geo,dict(rules,keep_single=True),q)["ok"])

    def test_multiple_lost_images_are_not_one_scenario(self):
        c=study(83)
        rules=controls(c)["policy"]
        geo=BodyClock(Path("."),"warehouse").goals
        x=Window("D3",680.,220.,10,False,True)
        route=((("D3",),("D4",),("D1",),("D2",)),)
        labels=("D4","D2")
        prices=[reserve(route,x,geo,rules,stored=tuple(s for j,s in enumerate(labels) if b[j]))
                for b in product((0,1),repeat=2)]
        protected=reserve(route,x,geo,dict(rules,cover_custody_loss=True),stored=labels)
        self.assertEqual(protected["custody_branches"],4)
        for field in ("motion","seconds","sends"):
            self.assertEqual(protected[field],max(r[field] for r in prices))
        self.assertFalse(reserve(route,x,geo,rules,stored=labels,until=0.)["ok"])

    def test_equal_histories_and_full_matrix(self):
        self.assertEqual(len(read_csv("CHECKS")),280)
        for item in read_csv("CHECKS"):
            self.assertEqual(item["same_departure"],"True")
            self.assertEqual(item["matched"],"True")
        all_rows=read_csv("PAIRS")
        self.assertEqual(len(all_rows),70)
        self.assertTrue(all(r["same_start"]==r["same_questions"]=="True" for r in all_rows))
        self.assertEqual([(r["task"],r["clock"],r["release"]) for r in all_rows if r["kept"]=="1"],
                         [("55","long","1"),("79","long","1")])
        self.assertEqual(len(read_csv("FAULTS")),20)
        self.assertEqual(len(read_csv("NATURAL")),32)
        self.assertEqual(len(read_csv("REFERENCE")),4)
        self.assertEqual(len(read_csv("EVIDENCE")),12)

    def test_repair_and_adjacency_grid(self):
        rows=read_csv("SCAN")
        self.assertEqual(len(rows),558)
        self.assertEqual(sum(v["missed"]=="True" for v in rows),164)
        self.assertEqual(sum(v["at_risk"]=="True" for v in rows),48)
        for v in rows:
            self.assertEqual(v["admitted_after"],v["two_paths_ok"])

    @skipUnless((root(79)/"flexed/digests.json").is_file(),"Private archived commissions required")
    def test_stored_versus_first_pending(self):
        cases,proof,_=history()
        self.assertEqual(len(cases),8)
        self.assertFalse(any(v["saved"] for v in cases))
        row=execute(79,1,"long","retain")
        self.assertEqual(row["goals"][-2:],["D3","D4"])
        self.assertEqual(row["motions"][-2:],["D3","H"])
        self.assertEqual(row["sources"][0]["intervening"],1)
        self.assertFalse(execute(79,0,"long","retain")["sources"])
        self.assertTrue(fault(79,"D3","digest")["redone"])
