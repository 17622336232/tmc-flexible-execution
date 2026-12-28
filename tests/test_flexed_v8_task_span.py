"""Boundary tests for historical task coverage, without any model calls."""
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import flexed_v8_task_span as span


def offer(test=True):
    terms = [["blocked", "=", False]]
    if test:
        terms.append(["extinguisher_present", "=", True])
    return dict(target=None, fields=["blocked","extinguisher_present"], tests=terms, rank=None, orders={})


def first(keys, t, empty=False):
    return dict(keys=keys, empty=empty, role=("q","instrument"), clean=True,
                begin=t, end=t+.2, wait=.2, images=keys, answers=keys)


class Coverage(unittest.TestCase):
    def test_no_changed_condition_or_extra_instructions(self):
        text = "检查入口，同时畅通且有灭火器。"
        standard = span.Source("unnamed",text,offer())
        self.assertEqual(span.identify(text+span.FORMAT,[standard])[1],"literal")
        for changed in (text.replace("且","或"),text+"附加一项。",text+span.FORMAT*2):
            self.assertEqual(span.identify(changed,[standard]), (span.EXTENDED,"additional",None))
        self.assertRaises(ValueError,span.identify,text,[standard,standard])
        self.assertIsNone(span.identify(text,[span.Source("unavailable",text,None)])[2])

    def test_supplied_quantities_and_identity_bound_together(self):
        text = "查询 R-2 货位。订单：R-2需要1箱；R-3需要3箱"
        response = dict(target="R-2",fields=["box_count","order_count"], tests=[], rank=None,
                        orders={"R-2":1,"R-3":3})
        s = span.Source("label",text,response)
        changed = "查询 R-7 货位。订单：R-7需要0箱；R-1需要3箱"
        label,mode,goal = span.identify(changed,[s])
        self.assertEqual((label,mode,goal.target),("label","slots","R-7"))
        self.assertEqual(dict(goal.orders), {"R-7":0,"R-1":3})
        for bad in (changed.replace("R-1","R-7"), changed+"！", changed.replace("0箱","-1箱"),
                    changed.replace("R-7需要","R-6需要"), changed.replace("查询","不查询"),
                    changed.replace(" R-7 "," R-7，附加 ")):
            self.assertEqual(span.identify(bad,[s])[0], span.EXTENDED)
        self.assertEqual(response["orders"]["R-2"], 1)

    def test_anonymous_negative_requires_explicit_permission(self):
        goal = span.Goal.parse(offer(),"test")
        rows = {"D1":({"extinguisher_present":False,"possible":True},"right")}
        known = span.obligations(goal,rows,True)
        self.assertEqual(known.denied,("S1",))
        self.assertFalse(known.settled)
        self.assertTrue(span.obligations(goal,rows,False).clash)
        complete = {k:({"extinguisher_present":False}, "photo"+k) for k in span.PAIR}
        self.assertTrue(span.obligations(goal,complete,True).settled)
        complete["D3"] = ({"extinguisher_present":True}, "new")
        self.assertFalse(span.obligations(goal,complete,True).settled)
        complete["S3"] = ({"asset_id":"P-7", "blocked":False}, "survey")
        self.assertTrue(span.obligations(goal,complete,True).settled)
        complete["S2"] = ({"asset_id":"P-7", "blocked":False}, "wrong")
        self.assertTrue(span.obligations(goal,complete,True).clash)

    def test_unknown_and_missing_field_keep_their_source(self):
        goal = span.Goal.parse(offer(),"test")
        photo = {"S1":({"asset_id":"P-1", "possible":False}, "pic")}
        self.assertNotIn("S1",span.obligations(goal,photo,True).retired)
        self.assertNotIn("D1",span.obligations(goal,photo,True).denied)
        photo["S1"][0]["blocked"] = True
        self.assertEqual(span.obligations(goal,photo,True).denied,("D1",))
        photo["D2"] = ({"extinguisher_present":None}, "unclear")
        self.assertTrue(span.obligations(goal,photo,True).clash)

    def test_named_target_never_guessed_from_pose(self):
        g = span.Goal.parse(dict(target="C-1", fields=["extinguisher_present"], tests=[],
                                 orders={},rank=None),"查 C-1")
        photos = {"D1":({"extinguisher_present":False}, "img")}
        self.assertFalse(span.obligations(g,photos,True).settled)
        photos["S1"] = ({"asset_id":"C-2"}, "front1")
        photos["S2"] = ({"asset_id":"C-1"}, "front2")
        self.assertFalse(span.obligations(g,photos,True).settled)
        photos["D2"] = ({"extinguisher_present":False}, "img2")
        self.assertTrue(span.obligations(g,photos,True).settled)
        self.assertTrue(span.obligations(g,photos,True,("C-7","C-8")).clash)

    def test_receipt_cannot_bind_another_station_or_unshown_source(self):
        claim = dict(evidence_image_id="photo",object_id="S2",facts={"reading":{"asset_id":"E1"}})
        for shown in ({},{"photo":"S1"}):
            self.assertFalse(span.absorb({},dict(accepted=["S2"]),dict(records=[claim]),shown))
        self.assertTrue(span.absorb({},dict(accepted=["S2"]),dict(records=[claim]),{"photo":"S2"}))
        self.assertFalse(span.absorb({},dict(accepted=["S2"],violations=["late"]),
                                     dict(records=[claim]),{"photo":"S2"}))

    def test_fixed_direction_and_revocation(self):
        goal = span.Goal.parse(offer(),"test")
        b = [first((k,),j,j==1) for j,k in enumerate(span.SITE,1)]
        e = [dict(t=.5,event="work-update",on_survey=True,scope=list(span.SITE))]
        self.assertTrue(span.primary(b,goal,True,e,paired=True)["fixed_first_only"])
        self.assertEqual(span.primary(b,goal,True,e)["grant"],"explicit")
        e.append(dict(t=2.5,event="work-update",on_survey=False))
        self.assertEqual(span.primary(b,goal,True,e)["grant"],"no")
        self.assertFalse(span.primary(b,goal,False,e))
        b[1]["clean"] = False
        self.assertFalse(span.primary(b,goal,True,e))

    def test_considered_is_not_authorized(self):
        action = dict(event="pair-delegation",accepted=True,batch=False,order=list(span.SITE),t=1.)
        removal = dict(event="selection",step=2,t=3.,stage="grouping",selected="each")
        self.assertEqual(span.offered([action,removal],2.,span.SITE),"no")
        self.assertEqual(span.offered([action,removal],4.,span.SITE),"evaluated")

    def test_prior_needs_a_different_finished_matching_layout(self):
        def sample(n,shape,end=4.,before=3.,answer=(1,),role="instrument"):
            contract = dict(role=("clock",role), answers=answer,sequence=span.SITE,shape=shape)
            return dict(family="task",n=n,end=end,begin=before,primary=contract)
        rows = [sample(1,"serial"),sample(1,"group"),sample(1,"group"),sample(2,"serial"),
                sample(2,"group",role="controller"),sample(3,"serial",answer=(0,)),sample(3,"group"),
                sample(4,"serial"), sample(4,"group",end=10.), sample(5,"serial",before=10.,end=12.)]
        span.series(rows)
        self.assertEqual(rows[-1]["earlier_pairs"],1)

    def test_public_denominators_and_sensitivity(self):
        with patch.object(span,"census",side_effect=AssertionError("raw access")):
            data,summary = span.public()
        self.assertEqual(len(data["COVERAGE"]),25)
        used = [r for r in data["COVERAGE"] if r["layouts"] and r["family"] != span.EXTENDED]
        self.assertEqual((len(used),sum(v["layouts"] for v in used)),(16,42))
        self.assertLess(summary["flexed","layout",None]["seconds"],summary["original","layout",None]["seconds"])
        self.assertGreater(summary["flexed","family",None]["seconds"],summary["original","family",None]["seconds"])
        for how in ("layout","family"):
            for paper in ("srdrone","typefly"):
                self.assertTrue(all(summary["flexed",how,r["family"]]["seconds"] >
                                    summary[paper,how,r["family"]]["seconds"] for r in used))

    @unittest.skipUnless((span.ROOT/"registration.json").exists() and
                         (span.root(97)/"registration.json").exists(),"Local development records")
    def test_sealed_census(self):
        book,counts,records = span.census()
        self.assertEqual(len(records),344)
        for key,rows in span.tables(book,counts,records).items():
            self.assertEqual(span.serialize(rows),Path(str(span.CSV)+key+".csv").read_text())
