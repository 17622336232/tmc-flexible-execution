"""Checks for pre-dispatch plans, ordering, revisions and retained failures."""
from csv import DictReader
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
from research.flexed_v8.evidence import Contract,Ledger,Requirement,Photo
from research.flexed_v8.field_changes import disturbed
from research.flexed_v8.unsent import discover,assess,bind_group
from research.flexed_v8.referee import read


def camera():
    a=Requirement("desk","正面")
    b=Requirement("boxes","左侧",allow_early=True)
    c=Requirement("fan","右侧",allow_early=True)
    state=Ledger(Contract((a,b,c),"右侧"),"v")
    x=Photo("i","正面","i",1,"v",began=.9)
    receipt=state.bind([x],1.2,"v")
    offer=[["boxes","左侧"],["fan","右侧"]]
    state.accept(receipt,dict(work=offer,records=[dict(object_id="desk",evidence_image_id="i",
                                                        facts=dict(visible=True))]),4.,"v")
    state.bind([x,Photo("j","左侧","j",6.,"v",began=5.9)],7.,"v")
    return state


def choose(book,latency,slots=4,mode="adaptive",views=("左侧","右侧")):
    singles=[dict(n=n,key=str((n,i)),duration=6.,ok=True,phase="continuation",block=str(i))
             for i in range(4) for n in (2,3)]
    joint=[dict(n=3,views=views,seconds=latency,complete=latency>0,block=str(i)) for i in range(4)]
    opts=read("config/flexed_v8_matched_01.json")["policy"]
    h=dict(medium=singles,joint_history=joint,motions={"左侧右侧":[2.3]},
           captures=[.18],archival_motion=dict(fail=0,successes=dict(median=.5)))
    state=dict(remaining=280.,images=2,sends=slots)
    return assess(book,"j",7.,state,opts,h,{},mode)


class UnsentTests(TestCase):
    def test_three_different_actions_and_real_budget(self):
        b=camera()
        self.assertEqual(choose(b,6.)["selected"],"defer")
        self.assertEqual(choose(b,12.)["selected"],"advance")
        self.assertEqual(choose(b,6.,1)["selected"],"wait")
        self.assertFalse(choose(b,6.,2)["proof"]["advance"]["admitted"])
        self.assertTrue(choose(b,6.,2)["proof"]["defer"]["admitted"])

    def test_shape_and_completeness_required(self):
        b=camera()
        for s in (choose(b,-1.),choose(b,1.,views=("正面","左侧"))):
            self.assertFalse(s["supported_pair"])
            self.assertNotEqual(s["selected"],"defer")

    def test_no_invented_authority_or_redundant_capture(self):
        b=camera()
        b.offers.clear()
        self.assertIsNone(discover(b,"j",7.,270.))
        b=camera()
        b.bind([Photo("z","右侧","z",7.,"v")],7.,"v")
        self.assertIsNone(discover(b,"j",7.,270.))
        b=camera()
        x,y,z=b.contract.work
        z=replace(z,gate=("boxes",True),report_gate=("boxes",True))
        b.contract=Contract((x,y,z),"右侧")
        b.offers={y,z}
        self.assertIsNone(discover(b,"j",7.,270.))
        b=camera()
        b.revise({"boxes":6.1},7.,"v")
        self.assertIsNone(discover(b,"j",7.,270.))

    def test_offer_must_still_be_true_at_issue(self):
        b=camera()
        pick=choose(b,6.)
        z=Photo("z","右侧","z",8.,"v",began=7.9)
        bound=b.bind([b.photos["j"],z],8.1,"v")
        issued=bind_group(pick,b,"z",bound,8.2)
        self.assertEqual([(v["name"],v["image_id"]) for v in issued],[("boxes","j"),("fan","z")])
        self.assertIsNone(bind_group(dict(pick,digest="other"),b,"z",bound,8.2))
        self.assertIsNone(bind_group(pick,b,"z",dict(bound,allowed=["fan"]),8.2))
        b.revise({"boxes":7.5},8.3,"v")
        self.assertIsNone(bind_group(pick,b,"z",bound,8.3))

    def test_future_duty_does_not_cancel_live_motion(self):
        b=camera()
        b.revise({"fan":6.5},7.,"v")
        self.assertFalse(disturbed(b,{"desk"},["j"],{}))
        b.revise({"boxes":6.5},7.,"v")
        self.assertTrue(disturbed(b,{"desk"},["j"],{}))
        b.revise({"desk":6.5},7.,"v")
        self.assertTrue(disturbed(b,{"desk"},["j"],dict(b.after)))

    def test_registered_failures_remain_visible(self):
        with open("docs/FLEXED_V8_UNSENT_PAIRS.csv") as fp:
            pairs=list(DictReader(fp))
        self.assertEqual(len(pairs),3)
        self.assertEqual(sum(int(v["correct"]) for v in pairs),3)
        self.assertFalse(any(v["both"]=="True" for v in pairs))
        with open("docs/FLEXED_V8_UNSENT_FIRST.csv") as fp:
            rows=list(DictReader(fp))
        self.assertEqual(sum(int(x["total"]) for x in rows),1348)
        first=next(x for x in rows if x["method"]=="experience" and x["tier"]=="6-on-6")
        self.assertEqual((first["success"],first["complete"]),("21","42"))

    def test_budget_release_and_reference_recheck(self):
        with open("docs/FLEXED_V8_UNSENT_REVISED.csv") as fp:
            revised=list(DictReader(fp))
        self.assertEqual(sum(int(v["success"]) for v in revised),659)
        with open("docs/FLEXED_V8_UNSENT_TYPEFLY.csv") as fp:
            patches=list(DictReader(fp))
        self.assertEqual(len(patches),180)
        self.assertTrue(all(x["success_before"]==x["success"] for x in patches))
        self.assertEqual(sum(r["accepted"]!=r["accepted_before"] for r in patches),2)

    @skipUnless(Path("outputs/flexed-v8/matched-v8-01/three-views").exists(),"Requires local photographs")
    def test_revision_during_exposure_requires_a_new_frame(self):
        from scripts.flexed_v8_unsent_missions import trial
        with TemporaryDirectory() as tmp:
            for k,t in (("side",7.15),("terminal",10.24)):
                for mode in ("experience","eager","common"):
                    key=(1,"three-views",k,t,mode,6,6,6,"none")
                    r=trial(Path(tmp)/(mode+k),key,None)
                    self.assertTrue(r["strict"])
                    self.assertEqual(r["stale"],0)
                    if k=="side":
                        self.assertGreater(r["pictures"],3)
