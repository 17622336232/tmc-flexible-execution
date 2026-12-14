"""Equal treatment for any freshly released detail in a single packet."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.pair_schedule import select
from test_flexed_v8_survey_loop import (CFG,Row,Ordinary,SITES,SURVEY,HISTORY,POSES,MOBILE,Costs,
                                      State,record,Timeline,lines)

OPT=dict(CFG["policy"],pair_survey=True,packet_reserve=True,packet_routing=True,compute_ms=100)
PRIOR=dict(HISTORY,mobile=[dict(v,duration=t,role=k) for v in MOBILE for k,t in (("S",9.),("D",5.))])
HERE=State(SITES,{"S1":False},"S2",0.,710.,12,3,220.,verified_finish=True)


class PacketPrice(unittest.TestCase):
    def test_loss_of_common_continuation_is_charged_before_moving(self):
        c=Costs(POSES,PRIOR)
        a=select(HERE,c,OPT,"flexed",can_redirect=True)
        b=select(HERE,c,OPT,"flexed",can_redirect=False)
        self.assertTrue(a["proof"]["ok"])
        self.assertEqual(a["selected"],"combine")
        self.assertEqual(b["why"],"return-risk")
        self.assertEqual(a["value"]["gain_s"],b["value"]["gain_s"])
        self.assertLess(b["value"]["after_return_s"],0.)
        self.assertEqual(select(HERE,c,OPT,"without-history",can_redirect=False)["selected"],"combine")
        # Fewer slots than either fallback, even with permission.
        self.assertEqual(select(replace(HERE,sends=11),c,OPT,"flexed",can_redirect=True)["selected"],"single")


class CoRead(Ordinary):
    def __init__(self,positive,disable):
        super().__init__()
        self.positive=positive
        self.disable=disable
        self.packets=[]

    def request(self,prompt,data,images):
        self.calls+=1
        self.requests.append(data)
        if self.calls>14:
            raise AssertionError("Request limit exceeded")
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.06)
        if self.calls==1:
            scope=dict(SURVEY)
            if self.disable!="absent":
                scope["on_owed"]="on_return"
            return dict(work=scope,action=dict(type="move",goal="S1"))
        at=data["geometry"]["station"]
        proposal=data.get("pending_surveys",[])
        source={r["station"]:r["image_id"] for r in proposal} if proposal else {at:data["current_image_id"]}
        if proposal:
            self.packets.append(tuple(source))
        rows=[]
        for k,image in source.items():
            if self.disable=="partial" and proposal and k!=self.positive:
                continue
            if k.startswith("D"):
                if not self.done.get("S"+k[1:]):
                    raise AssertionError("Unauthorized closeup")
                answer="EQ-20"
            else:
                answer=k==self.positive
            self.done[k]=answer
            rows.append(record(k,answer,image))
        detail="D"+self.positive[1:]
        if proposal and self.positive in source:
            result=dict(records=rows,action=dict(type="move",goal=detail))
            if self.disable=="cancel":
                result["work"]=dict(SURVEY,on_owed="cancel")
            if self.disable=="urgent":
                result["action"]["immediate"]=True
            return result
        missing=[k for k in SITES if k not in self.done]
        if self.done.get(self.positive) is True and detail not in self.done:
            missing.append(detail)
        return dict(records=rows,action=dict(type="move",goal=(missing+["H"])[0]))


class PacketControl(unittest.TestCase):
    def trial(self,positive,disable):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            raw=Row(root/"photos")
            settings=dict(CFG,policy=OPT)
            bot=control.RowRobot(raw,PRIOR,settings,root)
            script=CoRead(positive,disable)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="fixture")):
                report,_=control.run(bot,settings["instruction"],root,lambda *args,**kw:None,720,
                    model=script,trace=Timeline(root/"timeline.jsonl"),method="without-history",
                    settings=settings,started=monotonic())
            self.assertEqual(report["outcome"],"accepted")
            self.assertEqual(len(report["records"]),7)
            self.assertEqual(script.packets[0],("S2","S3"))
            self.assertTrue(bot.ledger.permits("H"))
            self.assertFalse(bot.ledger.violations)
            return raw.route,lines(root/"scheduler.jsonl")

    def test_both_new_positives_can_be_rescheduled_only_with_consent(self):
        for site in ("S2","S3"):
            route,events=self.trial(site,None)
            self.assertEqual(route,list(SITES)+["D"+site[1:],"H"])
            self.assertTrue(any(r.get("reason")=="newly-released-packet" for r in events))
            for stop in ("cancel","absent","partial","urgent"):
                route,events=self.trial(site,stop)
                self.assertEqual(route[4],"D"+site[1:])
                self.assertFalse(any(r.get("reason")=="newly-released-packet" for r in events))
class MatchedReadTests(unittest.TestCase):
    def test_real_faster_reader_must_not_regret_using_the_original_clock(self):
        slow=[dict(v,block="artificial-%d/original"%i,duration=12.) for i,v in enumerate(MOBILE)]
        matched=[dict(v,duration=4.3) for v in MOBILE]
        opt=dict(OPT,comparable_reader=True)
        timings=Costs(POSES,dict(HISTORY,mobile=matched+slow))
        guarded=select(HERE,timings,opt,"flexed",can_redirect=True)
        self.assertEqual(guarded["selected"],"single")
        self.assertEqual(guarded["value"]["different_reader"],16)
        self.assertGreater(guarded["mixed_support"]["gain_s"],guarded["value"]["matched_gain_s"])
        long=Costs(POSES,dict(HISTORY,mobile=[dict(v,duration=9.) for v in matched]+slow))
        self.assertEqual(select(HERE,long,opt,"flexed",can_redirect=True)["selected"],"combine")
        slow[0]["status"]="timeout"
        self.assertEqual(select(HERE,long,opt,"flexed",can_redirect=True)["selected"],"single")

    def test_chronological_predictions_only_include_completed_previous_groups(self):
        from scripts.flexed_v8_mobile_reader import rolling
        data=[dict(status="complete",block="g01/"+str(k),n=3,role="S",duration=4.)for k in range(4)]
        data.extend(dict(status="complete",block="g02/"+str(k),n=3,role="S",duration=24.)for k in range(6))
        data.append(dict(status="timeout",block="g03/a",n=3,role="S",duration=45.))
        r=rolling(data,4)
        self.assertEqual([x["same"] for x in r["rows"]],[4.]*6)
        self.assertEqual(len(r["failed"]),1)
