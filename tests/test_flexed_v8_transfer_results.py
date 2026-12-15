"""Evidence tests for cross-contract transfer and counterfactual assumptions."""
from csv import DictReader
from pathlib import Path
from unittest import TestCase

from scripts.flexed_v8_completion_delta import COHORTS,contrast
from scripts.flexed_v8_flight_clocks import load,check_cpu,percentiles
from scripts.flexed_v8_material_sensitivity import stress
from scripts.flexed_v8_question_shape import match
from scripts.flexed_v8_results_view import build


def table(name):
    with Path("docs/FLEXED_V8_"+name+".csv").open(newline="") as f:
        return list(DictReader(f))


class History(TestCase):
    def test_stress_changes_only_known_success_after_submission(self):
        class Camera:
            first="stock"
            precollect=True
            @staticmethod
            def valid(name,x):
                return name=="stock" and x in (1,2)
            @staticmethod
            def matches(x):
                return x==1
        row=dict(n=1,field="stock",duration=9.,write_s=1.,outcome=[1],status="complete")
        raw=dict(two_views=[row,dict(row,duration=25.,outcome=[2]),
                            dict(row,status="timeout",duration=45.,outcome=[]),
                            dict(row,n=2,outcome=[1,2]),dict(row,field="other")])
        out=stress(raw,Camera,2.,"none")["two_views"]
        self.assertEqual(out[0],dict(row,duration=17.,outcome=[2]))
        self.assertEqual(out[1],out[2])
        self.assertEqual(out[2:],raw["two_views"][2:])
        self.assertEqual(row["duration"],9.)
        self.assertEqual(raw,stress(raw,Camera,1.,"observed"))
        with self.assertRaises(ValueError):
            stress(raw,Camera,1.,"best")

    def test_all_hidden_return_masks_share_one_initial_decision(self):
        rows=table("HISTORY_STRESS")
        self.assertEqual(len({(r["group"],r["historical_factor"],r["assumption"]) for r in rows}),36)
        self.assertEqual(sum(int(r["masks"]) for r in rows),576)
        self.assertEqual(sum(r["unmodified"]=="True" for r in rows),3)
        for r in rows:
            self.assertEqual(int(r["masks"]),16)
            self.assertEqual(len(r["first"].split()),1)
            self.assertEqual(int(r["expired"]),0)
            self.assertEqual(r["unmodified"]=="True",
                             float(r["historical_factor"])==1 and r["assumption"]=="observed")
        choices={r["assumption"]:r["first"][0] for r in rows
                 if r["group"]=="68" and float(r["historical_factor"])==.25}
        self.assertEqual(choices,{"none":"G","observed":"W","all":"P"})

    def test_matching_question_does_not_filter_on_outcome(self):
        a,b=dict(block="x",matching=False),dict(block="y",matching=True)
        t={"x":{"k"},"y":{"m"}}
        samples=[dict(block="x",status=s) for s in ("timeout","unresolved","complete")]
        self.assertEqual(match(t,"k",[a,b],samples),dict(series=[a],two_views=samples))
        t["x"].add("m")
        with self.assertRaises(ValueError):
            match(t,"k",[a,b],samples)
        for row in table("READING_SHAPE"):
            if row["upper_risk"] and float(row["upper_risk"])>0:
                self.assertEqual(row["selected"],"each")
                self.assertFalse(row["lower_gain_s"])
            self.assertLessEqual(int(row["mismatched"]),int(row["pairs"]))

    def test_fallback_is_decided_before_observing_the_live_reply(self):
        from scripts.flexed_v8_history_match import narrow
        tags={"a":"aa","b":"aa","c":"bb"}
        rows=[dict(block=q,field="entry",n=1,write_s=.2,status=s)
              for q,s in (("a","complete"),("b","timeout"),("c","complete"))]
        rows.append(dict(rows[2],field="lamp"))
        self.assertEqual(narrow(rows,tags,"aa","entry",2),([rows[0],rows[1],rows[3]],"reader"))
        self.assertEqual(narrow(rows,tags,"aa","entry",3),(rows,"fallback"))
        rows.append(dict(rows[-1],block="future"))
        with self.assertRaises(ValueError):
            narrow(rows,tags,"aa","entry",2)

class LatestCohort(TestCase):
    def test_interruption_before_offer_cannot_hide_a_missing_schedule(self):
        from scripts.flexed_v8_flight_clocks import before_delegation
        q=dict(error=dict(code="timeout",type="TransportError"),connection_phase_seconds=dict(connecting=.01))
        g=dict(strict=False,calls=1,sends=1,compute_s=0,advances=0,movement_s=0,
               route=[],choices={},failures=["timeout","failed-request"])
        self.assertTrue(before_delegation([q],g))
        for update in ({"strict":True},{"sends":2},{"movement_s":.1},{"choices":{"wait":1}},
                       {"calls":0},{"route":["S1"]},{"compute_s":.002}):
            self.assertFalse(before_delegation([q],dict(g,**update)))
        self.assertFalse(before_delegation([dict(q,connection_phase_seconds=dict(submitted=1.))],g))
        self.assertFalse(before_delegation([dict(q,output={"work":"any"})],g))

    def test_all_attempts_count_and_no_invented_decision(self):
        stamps,flights=load(transfer=True)
        self.assertEqual(len(flights),16)
        writes=table("MIXED_WRITES")
        self.assertEqual(sum(int(r["attempts"]) for r in writes),74)
        self.assertEqual(sum(int(r["written"]) for r in writes),72)
        self.assertEqual(sum(int(r["connecting_timeouts"]) for r in writes),2)
        self.assertFalse(any(int(r["pre_write"])+int(r["no_write"]) for r in writes))
        self.assertEqual(sum(int(v["dispatched"]) for v in flights),sum(x["kind"]=="model" for x in stamps))
        self.assertEqual(sum(v["passed"]=="True" for v in flights),14)
        self.assertEqual(sum(v["complete_except_transport"]=="True" for v in flights),15)
        failed=[r for r in flights if r["passed"]!="True"]
        self.assertTrue(all(float(r["restricted_s"])==720 and float(r["elapsed_s"])<720 for r in failed))
        self.assertEqual({r["method"]:r["complete_except_transport"] for r in failed},
                         {"typefly":"True","flexed":"False"})
        spent=table("MIXED_CPU")
        check_cpu(spent,flights)
        self.assertFalse(any(r["group"]=="73" for r in spent))
        self.assertEqual(percentiles(spent)["late"],sum(int(r["over_budget"]) for r in flights))
        expected=contrast([c for c in COHORTS if c[-1]=="transfer-02"])
        self.assertEqual([{k:str(v) for k,v in r.items()} for r in expected],table("MIXED_DELTAS"))
        self.assertTrue(all(not r["overlap"] for r in table("MIXED_DELTAS") if r["paired"]=="False"))
        menu=table("MIXED_MOVES")
        self.assertTrue(all(r["group"]!="row-cross73" for r in menu))
        self.assertEqual(sum(r["dispatched"]=="True" for r in menu),11)
        self.assertEqual(sum(r["strict_use"]=="True" for r in menu),10)
        photos=table("MIXED_LOCAL_MATERIAL")
        self.assertEqual([r["photo"] for r in photos],["False"])
        report=build(stamps,flights,menu,photos)
        self.assertIn("首问即超时",report)
        self.assertIn("没有拍照",report)
        self.assertNotIn("这份照片发送 0 次",report)
        self.assertNotIn("组 64",report)

    def test_release_order_is_not_unique_and_missing_clocks_are_retained(self):
        rows=table("MIXED_ORDERS")
        self.assertEqual(len(rows),60)
        missing=[r for r in rows if r["status"]!="controlled"]
        self.assertEqual(len(missing),4)
        self.assertTrue(all(not v["elapsed"] and v["source"]=="minus-others" and
                            v["policy"]=="unchanged" for v in missing))
        pairs={(r["source"],r["service"],r["policy"]):r for r in rows}
        for (clock,service,policy),r in pairs.items():
            if policy=="online-rule":
                fixed=pairs[clock,service,"fixed-return"]
                for k in ("route","elapsed","calls","shots","wait"):
                    self.assertEqual(r[k],fixed[k])
                self.assertEqual(r["switches"],"1")
        for r in table("MIXED_PROBES"):
            self.assertEqual((r["survey_widths"],int(r["local_checks"])),("4",4))
            self.assertFalse(int(r["same_image_questions"])+int(r["duplicate_in_program"]))

    def test_omit_every_task_family_as_a_whole(self):
        from scripts.flexed_v8_results_view import families,family_checks
        groups=families()
        checks={r["omitted"]:r for r in family_checks(groups)}
        report=Path("docs/FLEXED_V8_FINDINGS.md").read_text(encoding="utf-8")
        self.assertEqual(set(checks),{None}|{task for task,_ in groups.values()})
        self.assertEqual(len(checks[None]["common_ids"]),20)
        for task,item in checks.items():
            self.assertEqual(set(item["ids"]),{i for i,(t,b) in groups.items() if t!=task})
            common={i for i in item["ids"] if all(v["passed"]=="True" for v in groups[i][1].values())}
            self.assertEqual(set(item["common_ids"]),common)
            def means(which):
                return " / ".join("%.2f"%item[which][m] for m in ("original","srdrone","typefly","flexed"))
            cols=[task or "全部保留",str(len(item["ids"])),means("restricted"),str(len(common)),means("elapsed")]
            self.assertIn("|"+"|".join(cols)+"|",report)
            for m,value in item["restricted"].items():
                costs=[float(v["elapsed_s"]) if v["passed"]=="True" else 720.
                       for v in (groups[i][1][m] for i in item["ids"])]
                self.assertAlmostEqual(value,sum(costs)/len(costs),5)
        dropped=checks["指定点位找灭火器"]
        self.assertEqual((len(dropped["ids"]),len(dropped["common_ids"])),(27,19))
        self.assertEqual(dropped["passed"],dict(original=22,srdrone=26,typefly=25,flexed=25))
        self.assertEqual(round(dropped["elapsed"]["flexed"],2),61.56)
        self.assertLess(checks[None]["elapsed"]["flexed"],checks[None]["elapsed"]["srdrone"])
        self.assertGreater(dropped["elapsed"]["flexed"],dropped["elapsed"]["srdrone"])

    def test_full_overview_and_replay_population(self):
        from scripts.flexed_v8_results_view import families,overview
        groups=families()
        self.assertEqual(len(groups),32)
        self.assertEqual(len({name for name,_ in groups.values()}),7)
        page=overview(groups)
        self.assertIn("689 次模型尝试",page)
        self.assertIn("超时后交齐",page)
        self.assertIn("仍有 19 个布局四方都成功",page)
        self.assertNotIn("image_id",page)
        from html.parser import HTMLParser
        class Anchors(HTMLParser):
            def __init__(self):
                super().__init__()
                self.links=[]
                self.ids=[]
            def handle_starttag(self,tag,attrs):
                for key,value in attrs:
                    if key in ("href","src"):
                        self.links.append(value)
                    if key=="id":
                        self.ids.append(value)
        parser=Anchors()
        parser.feed(page)
        self.assertTrue(parser.links)
        self.assertEqual(len(set(parser.ids)),len(parser.ids))
        self.assertTrue(all(u.startswith("#") and u[1:] in parser.ids for u in parser.links))
        for n in range(62,74):
            self.assertEqual(page.count('id="g%d"'%n),1)
        policies=table("HISTORY_MATCH")
        self.assertEqual(len(policies),36)
        self.assertTrue(all(not r["elapsed"] and not r["extra_s"] for r in policies if r["group"]=="73"))
        for r in table("HISTORY_TRANSFER"):
            self.assertEqual(bool(r["difference"]),r["status"]=="conditional")
        for r in table("MIXED_MATCHED_EVIDENCE"):
            self.assertEqual(bool(r["elapsed"]),r["status"]=="conditional")
            if r["group"]=="73":
                self.assertEqual(r["status"],"no-opening-offer")

class MatchedMovement(TestCase):
    def test_complete_release_only_and_no_future_lookahead(self):
        from scripts.flexed_v8_physical_support import release
        surveys=[dict(event="receipt",accepted=["S%d"%i],remaining=["D3"]) for i in range(1,5)]
        with self.assertRaises(ValueError):
            release(surveys[:-1])
        self.assertEqual(release(surveys+[dict(event="receipt",accepted=["D3"],remaining=[])]),("D3",))
        with self.assertRaises(ValueError):
            release(surveys[:-1]+[dict(surveys[-1],remaining=["D3","D3"])])
        with self.assertRaises(ValueError):
            release(surveys[:-1]+[dict(surveys[-1],conflict=["S4"])])

    def test_clock_uses_entire_observed_via_and_home_legs(self):
        from scripts.flexed_v8_physical_support import extract
        moves=["S1","via-S1","D1","home-leg-7","H"]
        log=[dict(t=t+2*i,event=k,key=m) for i,m in enumerate(moves)
             for t,k in enumerate(("move_start","move_end"))]
        record=extract(log,["S1","D1","H"])
        self.assertEqual([x["seconds"] for x in record],[1,2,2])
        self.assertEqual(record[1]["source"],"S1")
        for changed in (log[:-1],log[1:],log[:3]+log[4:],
                        [*log,dict(event="camera_start",t=12)]):
            with self.assertRaises(ValueError):
                extract(changed,["S1","D1","H"])

    def test_only_missing_edges_can_be_filled(self):
        from scripts.flexed_v8_own_clocks import Clock
        from scripts.flexed_v8_same_material import Unsupported
        c=Clock.__new__(Clock)
        c.clocks={("move","H","S"):5.}
        c.additional={}
        c.used=[]
        c.check=[]
        c.add([dict(source="H",target="S",seconds=6.),dict(source="S",target="H",seconds=7.)])
        self.assertEqual(c("move","H","S"),5.)
        self.assertEqual(c("move","S","H"),7.)
        self.assertEqual(c.used,["S-H"])
        with self.assertRaises(Unsupported):
            c("photo","S","S")
        with self.assertRaises(Unsupported):
            c("move","S","D")

    def test_clock_update_is_complete_and_never_selects_on_success(self):
        from scripts.flexed_v8_clock_upgrade import eligible,upgrade
        old=[dict(field="q",block=str(n),n=1,status="complete",duration=4.,write_s=None)
             for n in range(4)]
        fresh=[dict(v,block="new-"+v["block"],write_s=1.) for v in old]
        fresh[1]["status"]="timeout"
        opts=dict(require_write=True,use_older_clocks=True,min_rows=4)
        self.assertFalse(eligible(old,old+fresh[:3],opts))
        self.assertEqual(eligible(old,old+fresh,opts),{("q",1)})
        self.assertEqual(upgrade(old,old+fresh,opts),old+fresh)
        with self.assertRaises(ValueError):
            upgrade(old,old[:-1]+fresh,opts)
        rows=table("CLOCK_CHANGE")
        self.assertEqual(len(rows),256)
        self.assertEqual(len({(r["scenario"],r["service"],r["facet"]) for r in rows}),256)
        self.assertTrue(all(float(r["delta_s"])==0 for r in rows if r["service"]==r["upload"]))

    def test_at_risk_or_one_sided_quotes_cannot_win(self):
        from scripts.flexed_v8_clock_upgrade import joint_price
        from research.flexed_v8.conditional_choice import Prefix
        proposals=(Prefix("P",("D1",)),Prefix("G",("S2",)))
        def quote(p,g,risk=0.):
            return dict(selected="P",alternatives=["P","G"],checks={k:dict(ok=True) for k in "PG"},
                        scores={k:dict(gain_s=s,risk_delta=risk if k=="P" else 0.,accepted=True)
                                for k,s in zip("PG",(p,g))})
        def choose(x,y):
            return joint_price(x,y,dict(margin=.25),proposals,False)
        self.assertEqual(choose(quote(6,3),quote(1,2))["selected"],"G")
        self.assertEqual(choose(quote(6,3),quote(1,.05,.1))["selected"],"W")
        q=quote(9,.1)
        del q["scores"]["P"]
        self.assertEqual(choose(quote(6,3),q)["selected"],"W")

class TwoClocks(TestCase):
    def test_pressure_includes_every_cell_even_if_it_expires(self):
        base=table("CLOCK_CHANGE")
        combined=table("CLOCK_STRESS")
        self.assertEqual(len(combined),64)
        for row in combined:
            originals=[v for v in base if (row["scenario"],row["service"],row["upload"])==
                       (v["scenario"],v["service"],v["upload"])]
            self.assertEqual(len(originals),4)
            self.assertEqual({v["calls"] for v in originals},{row["calls"]})
            for name,column in (("none","original_delta"),("both","updated_delta")):
                ref=next(v for v in originals if v["facet"]==name)
                self.assertAlmostEqual(float(row["elapsed"])-float(ref["seconds"]),float(row[column]),5)
        self.assertEqual(sum(int(v["expired"]) for v in combined),1)

    def test_all_direct_evidence_and_no_hidden_correction(self):
        runs=table("OWN_CLOCKS")
        self.assertEqual(len(runs),36)
        direct=table("MOTION_CALIBRATION")
        self.assertEqual(len(set(r["group"] for r in direct)),5)
        self.assertFalse(any(abs(float(r["discrepancy_ms"]))>1 for r in direct))
        for v in runs:
            if v["group"]=="73":
                self.assertFalse(v["elapsed"])
                self.assertEqual(v["status"],"no-opening-offer")
                continue
            self.assertTrue(v["elapsed"])
            for feature in v["used"].split():
                self.assertTrue(any(k["group"]==v["group"] and k["origin"]+"-"+k["destination"]==feature
                                    for k in direct))
            if v["scope"]=="release" and v["bank"]=="online-rule":
                ref=next(k for k in runs if k["scope"]=="release" and k["sim_service"]==v["sim_service"]
                         and k["bank"]=="fixed-return")
                self.assertEqual(v["elapsed"],ref["elapsed"])
        self.assertTrue(any(r["bank"]=="wider" and float(r["extra"] or 0)>0 for r in runs))
