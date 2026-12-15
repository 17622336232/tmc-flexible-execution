"""Only the evaluation test translates a score specification to a positive control."""
import unittest
from research.flexed_v8.requirements import Goal
from scripts.flexed_v8_language import FAMILIES,example,groups,check,material,score_reply,CASES


def reference(f):
    _,rows,spec=example(f,0)
    tests=[]
    rank=None
    if f=="thermal_minimum":
        rank=["temperature","min"]
    else:
        for k,op in (("predicate","="),("greater",">"),("less_equal","<=")):
            tests.extend([name,op,v] for name,v in spec.get(k,{}).items())
        for k,op in (("unequal","!="),("less_than_fields","<"),("greater_than_fields",">")):
            if k in spec:
                a,b=spec[k]
                tests.append([a,op,b])
    orders={r["identity"]:r["order_count"] for r in rows} if "order_count" in spec["required"] else {}
    return dict(fields=spec["required"],target=spec.get("target"),rank=rank,orders=orders,tests=tests)


def parsed(f):
    return Goal.parse(reference(f),example(f,0)[0])


class Language(unittest.TestCase):
    def test_plain_24(self):
        self.assertEqual(len(FAMILIES),24)
        self.assertEqual(sorted(v for g in groups().values() for v in g.values()),sorted(FAMILIES))
        for k in groups():
            _,d,images=material(k)
            self.assertEqual(images,[])
            self.assertEqual(set(d),{"tasks"})
            self.assertEqual(len(d["tasks"]),4)
            for t in d["tasks"]:
                self.assertEqual(set(t),{"key","instruction"})
                self.assertNotIn("object_id",t["instruction"])
                self.assertNotIn("facts",t["instruction"])
                self.assertNotIn("predicate",t["instruction"])

    def test_reference_and_scorer_disagree_for_wrong_task(self):
        for f in FAMILIES:
            with self.subTest(f=f):
                grade=check(f,reference(f))
                self.assertTrue(grade["passed"],grade)
                self.assertEqual(grade["matched"],CASES)
        for a,b in (("shortage","overstock"),("clear_exit","blocked_exit"),
                    ("locate","temperature"),("temperature","thermal_minimum")):
            self.assertFalse(check(a,reference(b))["passed"])
        for f in ("temperature","safe_equipment","parking","vehicle_search","fire_and_access",
                  "crack_and_heat","large_inventory"):
            x=reference(f)
            x["tests"].pop()
            self.assertFalse(check(f,x)["passed"],f)
        x=reference("temperature")
        x["tests"][0][1]=">="
        self.assertFalse(check("temperature",x)["passed"])
        x=reference("thermal_minimum")
        x["rank"][-1]="max"
        self.assertFalse(check("thermal_minimum",x)["passed"])

    def test_target_and_order_source_require_exact_identity(self):
        g=parsed("locate")
        self.assertFalse(g.progress(["x"],[("x","temperature",66,"ok")],closed=True).settled)
        self.assertTrue(g.progress([g.target],[(g.target,"temperature",0,"ok")]).settled)
        d=reference("locate")
        with self.assertRaises(ValueError):
            Goal.parse(d,d["target"]+"9")
        x=reference("shortage")
        k=next(iter(x["orders"]))
        x["orders"][k]+=1
        with self.assertRaises(ValueError):
            Goal.parse(x,example("shortage",0)[0])
        q=parsed("shortage")
        s=q.progress([k],[(k,"order_count",0,"image"),(k,"box_count",0,"image")],closed=True)
        self.assertEqual(s.selected,(k,))
        self.assertFalse(q.progress(["extra"],[("extra","box_count",2,"image")],closed=True).settled)

    def test_ties_await_coverage_and_conflict(self):
        g=parsed("thermal_minimum")
        lst=["a","b","c"]
        readings=[(i,"temperature",v,i+"-image") for i,v in zip(lst,[67,67,80])]
        self.assertFalse(g.progress(lst,readings).selected)
        self.assertFalse(g.progress(lst,readings[:2],closed=True).selected)
        self.assertEqual(g.progress(lst,readings,closed=True).selected,("a","b"))
        conflict=g.progress(lst,readings+[("b","temperature",64,"another")],closed=True)
        self.assertFalse(conflict.settled)
        self.assertFalse(conflict.selected)
        self.assertFalse(g.progress([],[],closed=True).settled)

    def test_no_guessing_unknown(self):
        g=parsed("fire_and_access")
        for r in (("p","blocked",0,"x"),("p","blocked",False,""),("p","blocked",True,None)):
            self.assertFalse(g.progress(["p"],[r],closed=True).settled)
        self.assertTrue(g.progress(["p"],[("p","blocked",True,"img")],closed=True).settled)
        self.assertEqual(g.progress(["p"],[("p","blocked",False,"img")],closed=True).needs,
                         (("p",("extinguisher_present",)),))

    def test_untrusted_output(self):
        bad=dict(action="move")
        f="parking"
        self.assertFalse(check(f,dict(reference(f),**bad))["passed"])
        for k in (None,{},[],0,1,"all",["x",0]):
            self.assertFalse(check(f,dict(reference(f),tests=[["restricted","=",k]]))["passed"])
        job=next(iter(groups()))
        tasks=[dict(reference(f),key=k) for k,f in groups()[job].items()]
        for data in (None,{},dict(jobs=[{}]),dict(jobs=tasks[::-1]),dict(jobs=tasks,action="move")):
            self.assertFalse(any(v["passed"] for v in score_reply(job,data)))


class Archive(unittest.TestCase):
    def test_file_binding_and_conflicts(self):
        from scripts.flexed_v8_evidence_transfer import project,binding
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from hashlib import sha256
        v=parsed("fire_and_access")
        stream=[(1,[("x","blocked",False,"one"),("y","blocked",True,"one")]),
                (2,[("x","extinguisher_present",True,"two")])]
        out=project(v,stream)
        self.assertFalse(out["points"][-1]["closed"])
        self.assertEqual(out["counts"]["selected"],1)
        self.assertEqual(out["counts"]["shared_sources"],1)
        self.assertEqual(out["counts"]["resolved_later"],1)
        with TemporaryDirectory() as tmp:
            f=Path(tmp)
            (f/"image.jpg").write_bytes(b"local photo")
            call=dict(input=dict(current_image_id="image"),image_sha256=[sha256(b"local photo").hexdigest()])
            self.assertEqual(binding(f,call),{"image"})
            (f/"image.jpg").write_bytes(b"other")
            self.assertEqual(binding(f,call),set())
            call["input"]["current_image_id"]="../image"
            self.assertEqual(binding(f,call),set())

if __name__=="__main__":
    unittest.main()
