"""Run from published, de-identified tables. No simulator or model access."""
from copy import deepcopy
from unittest import TestCase
from csv import DictReader

from scripts.flexed_v8_field_sensitivity import compare,contrasts
from scripts.flexed_v8_field_view import data,render,METRICS,SOURCES,GROUPS


class FieldResults(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first=data(METRICS.parent/"FLEXED_V8_JOINT",SOURCES,False)
        cls.second=data(METRICS.parent/"FLEXED_V8_FIELD",GROUPS,True)

    def test_metrics_cannot_drop_service_errors(self):
        book=self.second[0]
        self.assertEqual(compare(book,"original","all")["positions"],7)
        self.assertEqual(compare(book,"original","both")["positions"],6)
        self.assertEqual(compare(book,"typefly","both")["positions"],5)
        self.assertEqual(compare(book,"typefly","four")["positions"],4)
        self.assertEqual(compare(book,"srdrone","all")["faster"],2)
        self.assertLess(compare(book,"srdrone","both")["min_leave_pct"],0)
        self.assertGreater(compare(book,"original","both")["min_leave_pct"],20)
        with (METRICS.parent/"FLEXED_V8_FIELD_SENSITIVITY.csv").open() as f:
            self.assertEqual(list(DictReader(f)),[{k:str(v) for k,v in r.items()} for r in contrasts()])

    def test_report_offline(self):
        html=render(self.first,self.second)
        self.assertEqual(html.count("<details "),14)
        for n in SOURCES+GROUPS:
            self.assertEqual(html.count('id="case-%d"'%n),1)
        for key in ("http:","https:","file:","/home/","fetch(","image_id","onboard_"):
            self.assertNotIn(key,html)
        self.assertIn("58.66",html)
        self.assertIn("37.3%",html)
        self.assertIn("第 82 组",html)

    def test_action_intersections_and_confirmation(self):
        from scripts.flexed_v8_flight_clocks import validate
        book,intervals,choices,cpu=self.second
        self.assertEqual((cpu["count"],cpu["late"]),(77,1))
        self.assertEqual(len(choices),23)
        self.assertEqual(sum(r["timely_accepted"]=="True" for r in choices),6)
        self.assertEqual(book[82]["typefly"]["unconfirmed"],"1")
        self.assertEqual(book[82]["srdrone"]["status_vetoes"],"1")
        self.assertEqual(book[87]["typefly"]["restricted_s"],"720")
        broken=deepcopy(intervals)
        broken[0]["end"]=broken[0]["start"]
        with self.assertRaises(ValueError):
            validate(broken,[v for b in book.values() for v in b.values()])
