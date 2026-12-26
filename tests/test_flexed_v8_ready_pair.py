"""A late real grant can release two actual photographs, never invent one."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8 import ready_pair
from scripts.flexed_v8_ready_control import play,surface
from test_flexed_v8_scalar_loop import history,pairs


def demo(*,when=14.,fourth=True,active=True,estimate=True,watch=None,pool=None,upload=None):
    panel=pairs()
    observations=[dict(status="complete",field="asset_id",n=1,outcome=[True],block=str(i),
                       duration=15.,write_s=1.,shape=panel[0]["shape"]) for i in range(4)]
    h=surface(history())
    bank=dict(series=[],detail=pool if pool is not None else panel,services=observations)
    return play(h,bank,panel[0] if upload is None else upload,(False,False,True,fourth),
                when,active,forecast=estimate,examine=watch)


class Joined(TestCase):
    def test_arrival_both_sides_of_receipt_and_issue_order(self):
        for t in (4.5,14.):
            witnessed=[]
            def check(log,model):
                issued=model.starts[model.calls]
                self.assertEqual(model.widths,[1,1,1,1,2])
                self.assertGreaterEqual(issued,model.accepted["S4"])
                self.assertGreaterEqual(issued,model.accepted["S3"])
                row=next(x for x in log if x["event"]=="consumed-material")
                self.assertEqual(row["site"],"D4")
                self.assertEqual(row["at"],"D3")
                self.assertEqual(row["photo"],model.asked[-2][1])
                self.assertEqual(row["exposure"],model.final_exposures["D4"])
                self.assertEqual(model.accepted["D4"],model.accepted["D3"])
                shot=model.env.frames[model.final_exposures["D3"]]
                self.assertEqual(shot["received"]>model.returned["S4"],t==4.5)
                self.assertEqual(len([k for k in model.env.frames.values() if k["key"]=="D3"]),1)
                self.assertEqual([k for k,_ in model.asked][-2:],["D4","D3"])
                witnessed.append(True)
            manual=demo(when=t,active=False)
            actual=demo(when=t,watch=check)
            self.assertEqual((manual["calls"],actual["calls"]),(7,6))
            self.assertEqual((actual["accepted"],actual["admitted"]),(1,6))
            self.assertTrue(witnessed)
            self.assertLess(actual["wait_s"],manual["wait_s"])

    def test_future_reply_cannot_unlock_itself(self):
        def verify(log,m):
            self.assertNotIn("D4",m.accepted)
            self.assertTrue(any(e.get("site")=="D4" and e["event"]=="unused-material" for e in log))
        case=demo(fourth=False,watch=verify)
        yes=demo()
        self.assertEqual(case["launches"],yes["launches"])
        self.assertFalse(case["accepted"])
        self.assertEqual(case["admitted"],5)

    def test_check_not_a_positive_quote(self):
        no=demo(estimate=False)
        self.assertGreater(no["checked"],0)
        self.assertEqual((no["price"],no["repriced"],no["accepted"]),(0,0,0))
        for archive in (pairs()[:3],pairs(17.)):
            self.assertFalse(demo(pool=archive)["accepted"])

    def test_do_not_issue_under_another_instruction_or_parallel_scope(self):
        saved=ready_pair.candidate
        def inspect(work):
            r=work.robot
            for changed in (dict(combine=False),dict(instruction_hash="not-this-task"),dict(parallel=False)):
                with patch.object(r,"timing_scope",replace(r.timing_scope,**changed)):
                    self.assertFalse(work.valid())
                    self.assertFalse(ready_pair.authorized(work))
                    self.assertIsNone(saved(work))
            with patch.object(work,"bound_task","different task"):
                self.assertFalse(work.valid())
            return saved(work)
        with patch.object(ready_pair,"candidate",inspect):
            self.assertEqual(demo()["accepted"],1)

    def test_old_or_changed_material_is_not_a_group(self):
        saved=ready_pair.candidate
        def inspect(work):
            src,item=work.historical
            with patch.object(work,"historical",(replace(src,epoch="past"),item)):
                self.assertIsNone(saved(work))
            with patch.object(work,"historical",(replace(src,digest="mismatch"),item)):
                self.assertIsNone(saved(work))
            with patch.object(work.loop,"held",None):
                self.assertIsNone(saved(work))
            return saved(work)
        with patch.object(ready_pair,"candidate",inspect):
            self.assertEqual(demo()["accepted"],1)
