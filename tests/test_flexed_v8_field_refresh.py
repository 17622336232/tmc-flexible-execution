"""Public replay and adversarial notification tests, no API or room assets."""
from collections import Counter
from csv import DictReader
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from research.flexed_v8.evidence import Ledger,Photo,Contract,Requirement
from research.flexed_v8.field_changes import Notices,LostTask,Recovery
from research.flexed_v8.field_revisit import target,select_refresh
from research.flexed_v8.referee import read


def row(name,img,value=True):
    return dict(object_id=name,evidence_image_id=img,facts={"visible":value})


def setup():
    a=Requirement("a","正面")
    b=Requirement("b","左侧",("a",True),("a",True),True)
    c=Requirement("c","右侧",("b",True),("b",True),True)
    other=Requirement("d","正面")
    state=Ledger(Contract((a,b,c,other),"右侧"),"v")
    x=Photo("original","正面","one",1.,"v")
    r=state.bind([x],2.,"v")
    state.accept(r,dict(records=[row("a","original"),row("d","original",False)]),3.,"v")
    y=Photo("side","左侧","two",4.,"v")
    state.accept(state.bind([y],5.,"v"),dict(records=[row("b","side")]),6.,"v")
    return state


def panels():
    display=Contract((Requirement("a","正面"),Requirement("b","左侧",allow_early=True),
                      Requirement("c","右侧",allow_early=True)),"右侧")
    book=Ledger(display,"v")
    book.offers.update(display.work)
    for i,item in enumerate(display.work[:2]):
        img=Photo(item.name,item.view,item.name,i*3+1,"v")
        book.accept(book.bind([img],i*3+2,"v"),dict(records=[row(item.name,item.name)]),i*3+3,"v")
    book.bind([Photo("c","右侧","c",7,"v")],8.,"v")
    book.revise({"b":9.},10.,"v")
    h=dict(medium=[dict(key=str(i),block=str(i),phase="continuation",n=3,duration=6.,ok=True) for i in range(5)],
           captures=[.17]*5,archival_motion={"successes":{"median":1.}},motions={"右侧左侧":[3.2]*4},
           repeat_samples={"右侧左侧":[.35]*5})
    opt=read("config/flexed_v8_matched_01.json")["policy"]
    state=dict(controlled_rejoin=True,submit_slot=False,now=10.,sent=8.,written=8.1,remaining=260.,images=3,sends=4)
    return book,h,opt,state


def data(name):
    with open("docs/FLEXED_V8_"+name+".csv") as f:
        return list(DictReader(f))


class RevisionTests(TestCase):
    def test_exposure_crossing_a_notice_has_no_credit(self):
        for began in (3.9,4.,None,4.0001):
            book=Ledger(Contract((Requirement("a","正面"),),"v"),"room")
            book.revise({"a":4.},4.1,"room")
            p=Photo("image","正面","abc",4.1,"room",began=began)
            keys=book.accept(book.bind([p],4.2,"room"),dict(records=[row("a","image")]),5.,"room")
            self.assertEqual(keys,["a"] if began==4.0001 else [])

    def test_reserved_retry_is_a_real_program(self):
        b,_,opt,s=panels()
        p=Recovery.begin(b,{"b","c"})
        self.assertEqual([q.name for q in p.due],["b","c"])
        self.assertEqual(p.retries,0)
        self.assertTrue(p.admits(b,"右侧",2,260.,opt))
        self.assertFalse(p.admits(b,"右侧",1,260.,opt))
        self.assertFalse(p.admits(b,"右侧",2,40.,opt))
        self.assertRaises(LostTask,p.accept,b)
        fresh=Photo("new","左侧","abc",12.,"v",began=11.)
        b.accept(b.bind([fresh],13.,"v"),dict(records=[row("b","new")]),14.,"v")
        pending=p.accept(b)
        self.assertEqual(pending.due,(b.contract.fields["c"],))
        b.revise({"c":14.},14.1,"v")
        self.assertRaises(LostTask,pending.accept,b)

    @skipUnless(Path("outputs/flexed-v8/matched-v8-01/three-views").exists(),"Private development images")
    def test_one_repair_on_live_driver_and_interpreter(self):
        from scripts.flexed_v8_revisit_missions import trial
        for f in ("incoming","renewal","twice"):
            for m in ("experience","pose","poll","srdrone"):
                with TemporaryDirectory() as d:
                    r=trial(Path(d),(1,"three-views","side","steady",m),None,fault=f)
                    self.assertEqual(r["strict"],f!="twice")
                    self.assertEqual(r["calls"],5 if f!="twice" else 4)
                    self.assertEqual(r["target_omissions"],1 if f!="twice" else 2)

    def test_matched_alerts_and_fixed_action_rule(self):
        entries=data("REVISIT_FAULTS")
        self.assertEqual(len(entries),144)
        self.assertEqual(sum(v["engine_accept"]=="True" for v in entries if v["fault"]=="slots"),1)
        self.assertEqual(sum(v["strict"]=="True" for v in entries if v["fault"]=="twice"),0)
        issued=[v for v in entries if v["fault"] in ("incoming","renewal")]
        self.assertEqual(sum(v["strict"]=="True" for v in issued),32)
        self.assertTrue(all(v["target_omissions"]=="1" and v["engine_accept"]=="True" for v in issued))
        def trace(arm):
            return [(v["form"],v["checkpoints"],v["calls"],v["observed"],v["strict"],v["early_cited"])
                    for v in issued if v["method"]==arm]
        self.assertEqual(trace("pose"),trace("experience"))

    def test_ancestor_change_during_service_preserves_shared_evidence(self):
        book=setup()
        q=book.bind([Photo("last","右侧","right",7,"v")],8.,"v")
        self.assertEqual(book.revise({"a":8.4},9.,"v"),("a","b"))
        self.assertEqual(book.accept(q,dict(records=[row("c","last")]),10.,"v"),[])
        self.assertEqual(book.facts,{"d":False})
        self.assertEqual(book.revise({"a":1.},11.,"v"),())
        self.assertEqual(book.after,{"a":8.4})
        self.assertEqual(book.generation,1)
        self.assertEqual(book.accept(book.bind([book.photos["original"]],12.,"v"),
                                     dict(records=[row("a","original")]),13.,"v"),[])
        img=Photo("new","正面","one",14.,"v",began=13.9)
        book.accept(book.bind([img],15.,"v"),dict(records=[row("a","new",False)]),16.,"v")
        self.assertTrue(book.report_ready(dict(outcome="accepted",records=[row("a","new",False),
                                                                          row("d","original",False)])))

    def test_expired_fact_or_ambiguous_boundary_cannot_authorize_delivery(self):
        book=Ledger(Contract((Requirement("a","正面"),),"正面"),"v")
        book.revise({"a":4.},5.,"v")
        last=Photo("x","正面","1",4.,"v")
        fresh=Photo("y","正面","2",5.2,"v",expires=7.,began=5.1)
        msg=dict(outcome="accepted",records=[row("a","y")])
        q=book.bind([last],5.,"v")
        self.assertEqual(book.accept(q,dict(records=[row("a","x")]),5.1,"v"),[])
        q=book.bind([fresh],5.5,"v")
        self.assertEqual(book.accept(q,msg,6.,"v"),["a"])
        self.assertTrue(book.report_ready(msg,now=6.))
        self.assertFalse(book.report_ready(msg,now=7.1))

    def test_revocation_invalidates_a_permit_even_if_renewed_in_that_answer(self):
        book=setup()
        # Notice arrives late. The new picture may establish the premise,
        # but the service did not have an updated receipt when sent.
        q=book.bind([Photo("new","正面","1",7,"v",began=6.95),Photo("item","左侧","2",7.2,"v")],8.,"v")
        book.revise({"a":6.9},8.5,"v")
        reply=dict(records=[row("a","new"),row("b","item")])
        self.assertEqual(book.accept(q,reply,9.,"v"),["a"])
        self.assertNotIn("b",book.facts)

    def test_wrong_scope_or_unmatched_response_cannot_issue_work(self):
        for notice in ({"unknown":1.},{"a":8.},{"a":float("nan")},{"a":True},None):
            book=setup()
            self.assertIsNone(book.revise(notice,7.,"v"))
            self.assertFalse(book.active())
            self.assertFalse(book.facts)
        book=setup()
        q=book.bind([book.photos["original"]],9.,"v")
        q["allowed"]=()
        self.assertFalse(book.accept(q,dict(records=[row("a","original")]),10.,"v"))
        self.assertTrue(book.unbound)

    def test_only_prior_offer_and_supported_duration_can_move(self):
        b,h,opts,state=panels()
        def choice(**kw):
            return select_refresh(b,"右侧",h,{},dict(state,**kw),opts)
        price=choice()
        self.assertEqual(price["selected"],"G")
        self.assertAlmostEqual(price["work_s"],.52)
        for variant in (dict(images=1),dict(written=11),dict(remaining=35),dict(sends=2),
                        dict(now=16),dict(controlled_rejoin=False)):
            self.assertEqual(choice(**variant)["selected"],"W")
        b.offers.remove(b.contract.fields["b"])
        self.assertIsNone(target(b,"右侧",8.))

    def test_notice_payload_preserves_the_other_subject_only(self):
        b=setup()
        signal={"epoch":"v","task":sha256(b"t").hexdigest(),"after":{"a":6.9}}
        robot=SimpleNamespace(evidence_updates=lambda:signal,evidence_scene_epoch=lambda:"v")
        c=Notices.bind(robot,b,"t",lambda *a,**kw:None)
        c.refresh(7.)
        old=dict(authorized_task="t",view_history=[{"image_id":"original"}],records=[row("b","side")])
        new=c.payload(old,7.)
        self.assertEqual(new["records"],[row("d","original",False)])
        self.assertEqual(new["current_evidence"]["permitted_sources"]["original"],["d"])
        signal.update(value=True)
        self.assertRaises(LostTask,c.refresh,8.)

    def test_public_tables_include_the_resets_and_wrong_readings(self):
        r=data("REFRESH_RECEIPTS")
        self.assertEqual(len(r),44)
        self.assertEqual(sum(int(v["accepted"]) for v in r),47)
        cases=data("REFRESH_AWARE")
        self.assertEqual(len(cases),94)
        self.assertTrue(all(v["exact"]=="True" for v in cases))
        self.assertEqual(sum(int(v["retained"]) for v in cases),116)
        m=data("REVISIT_CONTROLS")
        self.assertEqual(len(m),112)
        self.assertEqual(sum(v["event"]=="reset" for v in m),24)
        self.assertEqual(sum(v["errors"]=="wrong-Sofa" for v in m),44)
        self.assertEqual(sum(v["strict"]=="True" for v in m),44)
        self.assertTrue(all(v["early_cited"]=="0" for v in m if v["phase"]=="no-window"))
        for v in data("REVISIT_RENDER"):
            self.assertEqual(int(v["actual_requests"]),0)
            self.assertAlmostEqual(float(v["elapsed"]),float(v["physical_s"])+float(v["wait_s"]),5)
