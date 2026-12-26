from collections import Counter
from csv import DictReader
from itertools import product
from pathlib import Path
from statistics import mean
from unittest import TestCase
import xml.etree.ElementTree as ET

from research.flexed_v8.service_exposure import issue_class, partial, survival
from scripts.flexed_v8_component_effects import additive
from scripts.flexed_v8_design_support import design, population
from scripts.flexed_v8_reverse_control import script_order,tree_order
from scripts.flexed_v8_serial_check import substitute


def public(name):
    with Path("docs/FLEXED_V8_"+name+".csv").open() as f:
        return list(DictReader(f))


class Exposure(TestCase):
    def test_transport_missing_is_unobserved(self):
        def classify(history,err=True):
            return issue_class(dict(error={"code":"timeout"} if err else None,
                                    connection_phase_seconds={k:0.1 for k in history.split()}))
        self.assertEqual(classify("connecting"),"no-connection")
        self.assertEqual(classify("connecting tcp"),"unknown-write")
        self.assertEqual(classify("connecting tls"),"unknown-write")
        self.assertEqual(classify("connecting",False),"unknown-write")
        self.assertEqual(classify("connecting submitted"),"failed-after-write")
        self.assertEqual(classify("connecting submitted",False),"returned")
        self.assertEqual(partial(None,.75).lower,180.)
        self.assertEqual(partial(None,.75).upper,720.)
        self.assertEqual(partial(60,.75).upper,225.)
        for duration,prob in [(721,1.),(-1,0.),(float("nan"),1.),(1,2)]:
            with self.assertRaises(ValueError):
                partial(duration,prob)

    def test_correlated_exposure_never_counts_a_burst_twice(self):
        tape=(True,False,False,True)
        self.assertEqual(survival(tape,0,width=2)["episode"],1.)
        self.assertEqual(survival(tape,2,width=2)["cyclic"],.25)
        self.assertEqual(survival(tape,2,width=2)["block"],0.)
        self.assertEqual(survival(tape,2,width=2)["episode"],.5)
        for t,n,k in [([],0,1),([1],1,1),(tape,True,2),(tape,2,3),(tape,5,2)]:
            with self.assertRaises(ValueError):
                survival(t,n,width=k)

    def test_published_seals(self):
        events=public("SPLIT_READS")
        self.assertEqual(len(events),48)
        loss=tuple(q["status"]=="timeout" for q in events)
        self.assertEqual([i+1 for i,v in enumerate(loss) if v],[25,26,34,36,41,47])
        self.assertEqual(sum(int(r["width"]) for r in events),88)
        self.assertEqual(sum(int(r["correct"]) for r in events),74)
        for r in public("SPLIT_EXPOSURE"):
            for k,v in survival(loss,int(r["calls"])).items():
                self.assertAlmostEqual(float(r[k]),v,6)
        self.assertEqual(sum(r["all_match"]=="True" for r in public("SPLIT_BARRIER")),4)


class Design(TestCase):
    def test_all_possible_arrangements_not_just_observed_ones(self):
        d=design()
        self.assertEqual(sum(len(set(r)) for r in d.values()),62)
        self.assertEqual(Counter(d[83]),Counter({format(i,"04b"):16 for i in range(16)}))
        self.assertEqual(Counter(d[82]),Counter({"0000":9,"0010":3,"0001":3,"0011":1}))
        self.assertEqual(d[82],d[86])
        self.assertEqual(d[84],d[85])
        self.assertEqual(Counter(d[81]),Counter(d[87]))
        self.assertTrue(all(m.count("1")==1 for m in d[85]))
        self.assertEqual(sum(m.count("1")>1 for m in d[81]),112)
        with self.assertRaises(ValueError):
            list(population(89))

    def test_interactions_are_not_added_twice(self):
        days={i:20.-9.*int(i==7) for i in range(8)}
        self.assertEqual(list(additive(days)),[3.,3.,3.])
        self.assertEqual(list(additive({i:20.-int(i&1) for i in range(8)})),[1.,0.,0.])
        with self.assertRaises(ValueError):
            list(additive({0:20,7:10}))

    def test_gaps_and_no_oracle_in_mixed_estimates(self):
        rows=public("DESIGN_PROGRAMS")
        for arm in ("frozen","srdrone","typefly","refreshed","assigned"):
            subset=[q for q in rows if q["arm"]==arm and q["task"]!="all"]
            all_row,=[q for q in rows if q["arm"]==arm and q["task"]=="all"]
            self.assertEqual(len(subset),7)
            for key in ("seconds","gain_vs_tree_s","gain_vs_script_s","calls","wait_s"):
                self.assertAlmostEqual(mean(float(r[key]) for r in subset),float(all_row[key]),5)
        for r in public("WAREHOUSE_EFFECTS"):
            self.assertEqual(int(r["different"]),0)
            self.assertAlmostEqual(float(r["vs_tree"]),sum(float(r[k]) for k in
                        ("extra","order_only","overlap_given_order")),5)
            self.assertAlmostEqual(float(r["vs_tree"]),sum(float(r[k]) for k in
                        ("extra","precollect","advance","order")),5)
        for r in public("SPLIT_SENSITIVITY"):
            if r["frequency"]=="design":
                self.assertEqual(int(r["distinct"]),40)
        for r in public("REVERSE_CONTROLS"):
            if r["control"]=="opportunistic" and r["task"] in ("81","83","87"):
                self.assertEqual(float(r["identical"]),1.)
        with self.assertRaises(ValueError):
            substitute([dict(group=1,phase=1,mask=1,arm=4)],[])

    def test_syntax_reorder_only_if_each_guard_remains_bound(self):
        p=["v('S1');","v('S2');","p('S1|S2');","?iv('S1')==True{i('D1');}",
           "?iv('S2')==True{i('D2');}","g('H');","s();"]
        new,lead=script_order((p,.64))
        self.assertEqual(lead,.64)
        self.assertEqual(new,p[:3]+p[3:5][::-1]+p[-2:])
        self.assertIsNone(script_order((new,lead)))
        self.assertIsNone(script_order((p[:3]+[p[4],p[4]]+p[-2:],lead)))
        x=ET.fromstring('<Sequence><Visit name="S1"/><Visit name="S2"/><Probe name="S1|S2"/>'
              +''.join('<Fallback><Inverter><Visible name="S%d"/></Inverter><Inspect name="D%d"/></Fallback>'
                      %(i,i) for i in (1,2))+'<Goto name="H"/><Submit/></Sequence>')
        changed=tree_order(x)
        self.assertEqual(x[3][1].get("name"),"D1")
        self.assertEqual(changed[3][1].get("name"),"D2")
        self.assertIsNone(tree_order(changed))
        x[3][1].set("name","D2")
        self.assertIsNone(tree_order(x))
