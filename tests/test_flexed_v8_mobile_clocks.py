"""Clock checks on miniature schedules. No model, renderer or archive required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.flexed_v8_mobile_clocks import roles,transfer,critical_path


class Durations(unittest.TestCase):
    def test_assign_first_judgments_only(self):
        jobs=[(i*2,i*2+1,"model",i) for i in range(1,5)]
        rows=[dict(event="receipt",call=i,accepted=items)
              for i,items in enumerate([[],["S1"],["S1"],["S2","D1"]],1)]
        labels=roles(rows,jobs,["S1","D1","S2"])
        self.assertEqual(labels,{1:"entry",2:"S1",3:None,4:"D1+S2"})
        with self.assertRaises(ValueError):
            roles(rows,jobs,["S1","S2"])
        with self.assertRaises(ValueError):
            roles(rows[:-1],jobs,["S1"])

    def test_joint_cannot_be_split_or_silently_assigned_zero(self):
        item=dict(roles={1:"entry",2:"D1+S2",3:None},durations={"entry":2.,"D1+S2":3.},
                  name="flexed",gross=6.,limit=60.,
                  action=[(3.5,6.5,"move","S3")],
                  services=[(0.,2.,"model",1),(3.,6.,"model",2),(8.,10.,"model",3)])
        with self.assertRaises(ValueError):
            transfer(item,{"entry":2.,"D1":2.,"S2":1.})
        same=transfer(item,item["durations"])
        self.assertEqual(same["service"],7.)
        self.assertEqual(same["blocking"],4.5)
        self.assertEqual(same["seconds"],10.5)
        short=transfer(item,{"entry":2.,"D1+S2":.25})
        self.assertEqual(short["overlap"],0.)
        self.assertEqual(short["service"],4.25)
        self.assertTrue(transfer(item,{"entry":60.,"D1+S2":3.})["capped"])

    def test_return_and_release_cannot_be_placed_before_their_read(self):
        with TemporaryDirectory() as tmp:
            ep=Path(tmp)
            robot=ep/"private/robot"
            flight=ep/"private/flight"
            robot.mkdir(parents=True)
            flight.mkdir()
            def put(f,rows):
                f.write_text("".join(json.dumps(r)+"\n" for r in rows))
            visits=["H","S1","D1"]
            put(robot/"scheduler.jsonl",[dict(event="receipt",accepted=[] if k=="H" else [k],call=i) for i,k in enumerate(visits,1)])
            put(robot/"model_calls.jsonl",[dict(input=dict(current_image_id=k)) for k in visits])
            put(flight/"flight.jsonl",[dict(event="camera_end",key=k,name=k,t=b) for k,b in zip(visits,(1,6,11))])
            for k in visits:
                (robot/(k+".json")).write_text(json.dumps(dict(exposure=k)))
            body=[(0,1,"photo","H"),(4,5,"move","S1"),(5,6,"photo","S1"),
                  (9,10,"move","D1"),(10,11,"photo","D1"),(14,15,"move","H")]
            jobs=[(1,4,"model",1),(6,9,"model",2),(11,14,"model",3)]
            grade=dict(method="flexed",elapsed_s=15.,evidence={"S1":{"call":2},"D1":{"call":3}})
            self.assertEqual(critical_path(ep,grade,jobs,body)["ideal_s"],15.)
            for n in (3,5):
                a,b,kind,k=body[n]
                with self.assertRaises(ValueError):
                    critical_path(ep,grade,jobs,body[:n]+[(a-.1,b,kind,k)]+body[n+1:])
class Grouping(unittest.TestCase):
    def test_never_read_a_field_released_by_the_same_request(self):
        from scripts.flexed_v8_mobile_clocks import contracted_time
        first=("job",1)
        positive=("job",2)
        closeup=("body",1)
        dependent=("job",3)
        spans={first:(0.,1.),positive:(1.,6.),closeup:(6.,7.),dependent:(7.,12.)}
        arcs={first:[],positive:[first],closeup:[positive],dependent:[closeup,positive]}
        self.assertEqual(contracted_time(spans,arcs,(),0.),12)
        self.assertIsNone(contracted_time(spans,arcs,(2,),0.))
        arcs[closeup]=[first]
        self.assertEqual(contracted_time(spans,arcs,(2,),3.),5)
        for invalid in ((1,),(2,3),(4,)):
            with self.assertRaises(ValueError):
                contracted_time(spans,arcs,invalid,2.)
