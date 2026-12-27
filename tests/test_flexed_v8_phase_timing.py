"""Public arithmetic/authority tests and optional archived-receipt integration."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import Mock

from research.flexed_v8.panel_timing import (difference,historical_pairs,service_span,typed,
                                             transport_window)
from scripts.flexed_v8_joint_protocol import (ARM,ARM_CAP,PREVIOUS,GROUPS,OPTIONS,USED,LIMIT,
                                               admission,study,trial)
from scripts.flexed_v8_plan_ready import readiness
from scripts.flexed_v8_stage_bank import BANK
from scripts.flexed_v8_stage_control import cell,prior,read
from scripts.flexed_v8_material_protocol import controls


def camera(values,seconds,scope="instrument"):
    return dict(values=values,duration=list(seconds),write_s=[1.]*len(seconds),
                scope=scope,status="complete",observations=[dict(scope=scope) for _ in seconds])


def example(i):
    answers=[True]*4
    return dict(block=str(i),field="blocked",disagreement=False,
                together=[camera(answers,[6.])],each=[camera(answers,[4.]*4)])


class Pricing(TestCase):
    def test_actual_leg_bounds(self):
        x=example(1)["each"][0]
        self.assertEqual(service_span(x,(1.,1.,1.)),13.)
        self.assertEqual(service_span(x,(20.,20.,20.)),7.)
        self.assertEqual(service_span(x,(0.,0.,0.)),16.)
        with self.assertRaises(ValueError):
            service_span(x,(1.,1.,1.,1.))
        x["write_s"]=[3.9]*4
        self.assertAlmostEqual(service_span(x,(20.,20.,20.)),15.7)

    def test_two_programs_no_mixing(self):
        x,y=example(1)["each"][0],example(1)["together"][0]
        self.assertEqual(difference(x,y,(1.,1.,1.),-2.,0.),(7.,7.))
        self.assertEqual(difference(x,y,(1.,1.,1.),-6.,.5),(2.,7.))
        self.assertEqual(difference(x,y,(1.,1.,1.),-12.,.5),(-2.,7.))

    def test_missing_and_mixed(self):
        rows=[example(i) for i in range(5)]
        rows[-1]["each"][0]["observations"][2]["scope"]="controller"
        self.assertFalse(typed(rows[-1]["each"][0]))
        pairs,rep=historical_pairs(rows,"blocked",4,uniform=True)
        self.assertEqual((len(pairs),rep["mixed"],rep["unpaired"]),(4,1,1))
        rows[-1]["together"][0]["status"]="unresolved"
        self.assertFalse(historical_pairs(rows,"blocked",4,uniform=True)[0])
        rows[-1]["together"][0]["status"]="complete"
        rows[0]["disagreement"]=True
        self.assertFalse(historical_pairs(rows,"blocked",4,uniform=True)[0])
        with self.assertRaises(ValueError):
            historical_pairs(rows+rows,"blocked",4,uniform=True)

    def test_no_unseen_release(self):
        rows=[example(i) for i in range(5)]
        extra=rows[-1]
        extra["each"]=[]
        extra["together"][0]["values"]=[True,False,True,True]
        plan=SimpleNamespace(gated=False,filters=(("blocked",False),),collective=False)
        samples,detail=transport_window(rows,"blocked",plan,None,(3.,3.,3.),{0:(0.,0.),1:(0.,0.)},
                                         dict(min_rows=4,service_bound=45))
        self.assertFalse(samples)
        self.assertEqual(detail["reject"],"unmatched-trigger-stratum")

    def test_no_account_substitution(self):
        store=Mock()
        store.status.return_value=dict(signed_in=True,plan_usage_enabled=True,access_token_valid=True)
        store.is_model_available.return_value=True
        self.assertEqual(readiness(store,"another"),"model-unavailable")
        store.get_access_token.assert_not_called()
        store.is_model_available.return_value=False
        self.assertEqual(readiness(store,"gpt-6.1-terra"),"model-unavailable")
        store.get_access_token.assert_not_called()


class BlockBudget(TestCase):
    def book(self):
        left=USED
        result=[]
        for n in PREVIOUS+GROUPS:
            for arm in trial(n)["order"]:
                used=min(ARM_CAP,left)
                result.append((n,arm,"sealed" if n in PREVIOUS else "new",used))
                left-=used
        self.assertEqual(left,0)
        return result

    def test_all_four_or_none(self):
        rows=self.book()
        n,m,_,_=rows[128]
        self.assertEqual(admission(rows,(n,m))["required"],56)
        self.assertRaises(RuntimeError,admission,rows,(n,"another"))
        rows[128]=(n,m,"active",0)
        self.assertRaises(RuntimeError,admission,rows,(n,m))
        self.assertEqual(admission(rows,(n,m),worker=True)["used"],USED)
        rows[128]=(n,m,"active",1)
        self.assertRaises(RuntimeError,admission,rows,(n,m),worker=True)
        rows[128]=(n,m,"sealed",2)
        self.assertEqual(admission(rows)["required"],42)
        for i in range(128,140):
            rows[i]=(*rows[i][:2],"sealed",14)
        self.assertLess(admission(rows)["available"],56)
        self.assertFalse(admission(rows)["admitted"])
        self.assertRaises(RuntimeError,admission,rows,rows[140][:2])
        self.assertRaises(ValueError,admission,rows[:-1])

    def test_no_task_or_layout_disclosure(self):
        for n in GROUPS:
            cfg=study(n)
            self.assertEqual(set(cfg["order"]),set(ARM))
            self.assertEqual(cfg["max_sends"],56)
            self.assertEqual((cfg["model"],cfg["effort"],cfg["deadline"]),("gpt-6.1-terra","medium",720))
            args=controls(cfg)
            self.assertTrue(all(args["policy"].get(k)==v for k,v in OPTIONS.items()))
            self.assertFalse(set(args)&{"order","seed","id","purpose","cohort","target","tests"})


@skipUnless(BANK.is_file(),"Private receipts stay local")
class WithArchivedClocks(TestCase):
    def test_fixed_new_protocol(self):
        import gc
        for n,expect in zip(GROUPS,(4,1,4,1,1,1,4)):
            bits=(False,True,False,False)
            history=prior(n,read(BANK))
            # Keep the original timer in the controller. Dispose of earlier
            # fixtures before starting each independent, timed mission.
            gc.collect()
            step=cell(n,bits,"ordinary","outcome",history)
            self.assertEqual(step["width"],expect,
                             (n,step["gate"],step["expired"],step["cpu_ms"]))
            if n in (74,80):
                self.assertFalse(step["P"])

    def test_retune_nothing_on_slow_service(self):
        bank=read(BANK)
        n=76
        a=prior(n,bank)
        first=cell(n,(False,)*4,"ordinary","outcome",a)
        later=cell(n,(True,)*4,"group-tail","outcome",a)
        self.assertEqual(first["width"],later["width"])
        self.assertEqual(first["width"],4)
        self.assertTrue(later["P"])
        # Change the known past, never the unseen simulation clock.
        # Use the historical template with an unfrozen, synthetic stress bank.
        slow=deepcopy(bank)
        for row in slow["series"]:
            for g in row["together"]:
                g["duration"]=[16.]
        self.assertEqual(cell(68,(True,)*4,"ordinary","outcome",prior(68,slow))["width"],1)
        self.assertEqual(cell(n,(True,)*4,"no-window","outcome",a)["P"],0)
