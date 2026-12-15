"""Registered four-arm records remain usable without private photographs."""
from csv import DictReader
from pathlib import Path
from unittest import TestCase

from scripts.flexed_v8_collective_review import comparison
from scripts.flexed_v8_completion_delta import COHORTS,contrast
from scripts.flexed_v8_flight_clocks import load,check_cpu,percentiles
from scripts.flexed_v8_results_view import build
from scripts.flexed_v8_material_report import decision_menu,released_account


def table(name):
    with Path("docs/FLEXED_V8_"+name+".csv").open(newline="") as src:
        return list(DictReader(src))


class WholeFlight(TestCase):
    def test_independent_costs(self):
        times,flights=load(release=True)
        self.assertEqual(len(flights),16)
        self.assertEqual(sum(int(r["dispatched"]) for r in flights),
                         sum(x["kind"]=="model" for x in times))
        check_cpu(table("RELEASE_CPU"),flights)
        self.assertEqual(percentiles(table("RELEASE_CPU"))["late"],
                         sum(int(r["over_budget"]) for r in flights))
        comparisons=list(contrast([r for r in COHORTS if r[-1]=="release-01"]))
        self.assertEqual([{k:str(v) for k,v in x.items()} for x in comparisons],table("RELEASE_DELTAS"))
        menu=table("RELEASE_MOVES")
        for r in menu:
            if r["dispatched"]=="True":
                best=max(float(r[k+"_gain_s"]) for k in "PG" if r[k+"_status"]=="eligible")
                self.assertEqual(float(r["expected_gain_s"]),best)
        photos=table("RELEASE_LOCAL_MATERIAL")
        self.assertTrue(any(r["group"]=="66" and float(r["photo_minus_verdict_s"])<0
                       and float(r["first_send_minus_verdict_s"])>0 and r["strict_use"]=="True" for r in photos))
        page=build(times,flights,menu,photos)
        self.assertNotIn("组 64",page)
        self.assertIn("预计整项",page)
        self.assertIn("66–69",page)

    def test_decisions_exclude_unsupported_plans(self):
        event=dict(selected="G",why="paired-bound",alternatives=["P","G"],
                   checks={"P":{"ok":True},"G":{"ok":True}},
                   scores={"P":dict(gain_s=8.,risk_delta=.1,accepted=False),
                           "G":dict(gain_s=1.,risk_delta=0.,accepted=True)})
        params=dict(margin=.25)
        menu=decision_menu(event,params)
        self.assertEqual((menu["P_status"],menu["P_gain_s"],menu["G_gain_s"]),("risk","",1.))
        event["scores"]["P"].update(accepted=True,risk_delta=0)
        with self.assertRaises(ValueError):
            decision_menu(event,params)

    def test_release_obligations_survive_an_exchange(self):
        events=[dict(event="receipt",t=1.,accepted=["S1","S2"],remaining=["D1","D2"],violations=[],conflict=[]),
                dict(event="selection",step=5,t=1.1,stage="released-order",selected="reorder",ready=["D1","D2"],
                     before=["D1","D2"],order=["D2","D1"],proposed=["D2","D1"],proof=dict(ok=True),
                     reference=dict(ok=True),blocks=4,compute_s=.02,gain_s=1.,risk_delta=0.),
                dict(event="pair-follow",t=1.2,step=5,next="D2",early=None,remaining=["D1","D2"])]
        def check():
            return released_account(events,dict(coverage="all"),dict(order=["S1","S2"]),
                                    dict(margin=.25,min_rows=4,compute_ms=40))
        self.assertEqual(check()["release_swaps"],1)
        events[0]["accepted"].pop()
        with self.assertRaises(ValueError):
            check()
        events[0]["accepted"].append("S2")
        events[2]["remaining"].pop()
        with self.assertRaises(ValueError):
            check()

    def test_ledger_query_review(self):
        for r in table("COLLECTIVE_QUERIES"):
            self.assertTrue(all(r[k]=="True" for k in
                            ("repeated","identical_images","same_facts","locked_entry")))
            self.assertAlmostEqual(float(r["raw_s"])-float(r["repeat_s"]),float(r["zero_service_s"]),5)
        sites=("S1","S2")
        _,v=comparison("p('S1|S2');p('S1|S2');s();",sites)
        self.assertEqual(v,["p('S1|S2');","s();"])
        for src in ("p('S1|S2');v('S2');p('S1|S2');","p('S2|S1');p('S1|S2');",
                    "p('S1');p('S1');","p('S1|S2');_1=p('S1|S2');"):
            self.assertIsNone(comparison(src,sites)[1])
        rows=table("RELEASE_REVERSE")
        self.assertEqual(len(rows),60)
        self.assertEqual(sum(float(r["extra_s"])>0 for r in rows),4)

    def test_pressure_does_not_create_access(self):
        for r in table("HISTORY_INFLUENCE"):
            self.assertEqual(int(r["removed"]),sum(int(r[k]) for k in
                      ("wait","local","advance","unpriced","clock_change","expired")))
        for r in table("RELEASE_MATCHED_EVIDENCE"):
            self.assertEqual(r["status"]=="conditional",bool(r["elapsed"]))
            if r["online_pass"]!="True":
                self.assertFalse(r["elapsed"])
