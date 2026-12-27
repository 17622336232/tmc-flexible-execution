"""Switching camera roles must isolate both service prices and source identities."""
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

from experiments.task_attack.model import observation_attachment
from research.flexed_v8.paired_support import align_primary
from research.flexed_v8.panel_timing import comparison_series
from research.flexed_v8.experience import Sample
from scripts.flexed_v8_profile_binding import Binding,Unsupported
from scripts.flexed_v8_reference_interval import stress


def reading(count):
    clock=len(count)
    values=[1,2,3,2]
    return dict(scope="instrument",status="complete",values=values,
        duration=[5.]*clock,write_s=[1.]*clock,observations=[
        dict(scope="instrument",status="complete",outcome=[v] if clock==4 else values)
        for v in count])


class Profile(TestCase):
    def setUp(self):
        self.options=dict(service_bound=48.,min_rows=4)
        self.order=("S1","S2","S3","S4")
        self.panels=[dict(shape="scalar",block="layout%d"%i,field="count",order=self.order,
            disagreement=False,each=[reading([1,2,3,2])],together=[reading([0])]) for i in range(4)]
        self.old=dict(first_streams=dict(series=["legacy"],network="prior",order=self.order),
             stage_series=self.panels,observed_shapes=[("count",2),("label",1)],
             camera_shapes={"count":"scalar"},last_reading="foreign",
             two_views=[dict(field="count",duration=81.),dict(field="label",duration=4.)])

    def test_no_retained_primary_or_tls(self):
        copy=deepcopy(self.old)
        data=align_primary(self.old,"count",self.options)
        self.assertEqual(self.old,copy)
        self.assertEqual(comparison_series(self,data),self.panels)
        self.assertNotIn("last_reading",data)
        self.assertIsNone(data["first_streams"]["network"])
        self.assertEqual(len(data["two_views"]),21)
        self.assertNotIn(("count",2),data["observed_shapes"])
        self.assertEqual(sum(v["duration"] for v in data["two_views"]),104.)
        self.assertIs(align_primary(self.old,"other",self.options),self.old)

    def test_reject_order_partial_or_over_transport_cap(self):
        for i in range(6):
            panels=deepcopy(self.panels)
            if i==0:
                panels.pop()
            elif i==1:
                panels[0].pop("order")
            elif i==2:
                panels[-1]["shape"]="old"
            elif i==3:
                panels[0]["order"]=tuple(reversed(self.order))
            elif i==4:
                panels[0]["together"][0]["duration"][0]=45.01
            else:
                panels[0]["disagreement"]=True
            data=align_primary(dict(self.old,stage_series=panels),"count",self.options)
            self.assertFalse(comparison_series(self,data))
            self.assertEqual(data["two_views"],[dict(field="label",duration=4.)])

    def test_empirical_censor_does_not_restore_the_observation(self):
        complete=[Sample(str(k),str(k),k+1.,(1.,)) for k in range(4)]
        censored=Sample("extra","0",720.,(-8.,))
        prices=lambda p:stress(complete,censored,1.,-2.,dict(
                    compute_ms=40.,margin=.25,resamples=8,min_rows=4),p)
        self.assertTrue(prices(0.)["time_test"])
        self.assertFalse(prices(1.)["time_test"])
        self.assertFalse(any(prices(v)["activated"] for v in (0.,.25,.5,.75,1.)))
        with self.assertRaises(ValueError):
            prices(-.1)


def packet(name):
    return dict(instrument="read",question_photos=[
        dict(image_id=name,view="S1",object_id="S1",field="count")],
        recent_images=[dict(image_id=name,view="S1")])


class Match(TestCase):
    def setUp(self):
        self.link=Binding()
        self.job=dict(input=packet("sealed"),instructions_sha256=sha256(b"read").hexdigest(),
             image_sha256=[sha256(b"image").hexdigest()],output=dict(records=[dict(object_id="S1",
               evidence_image_id="sealed",facts=dict(count=2))]))
        self.data=packet("local")
        self.photos=[observation_attachment("local",b"image",current=False)]

    def test_match_exact_except_name(self):
        before=deepcopy(self.job)
        out=self.link(self.job,"read",self.data,self.photos)["records"]
        self.assertEqual(self.job,before)
        self.assertEqual(self.data,packet("local"))
        self.assertEqual(out[0]["facts"],dict(count=2))
        self.assertEqual(out[0]["evidence_image_id"],"local")
        self.assertEqual(self.link.restore(out),self.job["output"]["records"])
        with self.assertRaises(Unsupported):
            self.link(self.job,"read",self.data,self.photos)
        with self.assertRaises(ValueError):
            self.link.restore([])

    def test_reject_mismatch_before_credit(self):
        for i in range(6):
            args=deepcopy([self.job,"read",self.data,self.photos])
            if i==0:
                args[1]="new question"
            elif i==1:
                args[2]["question_photos"][0]["field"]="new"
            elif i==2:
                args[2]["recent_images"][0]["view"]="S2"
            elif i==3:
                args[3][0]["data"]=b"another"
            elif i==4:
                args[3]=[observation_attachment("local",b"image",current=True)]
            else:
                args[0]["output"]["records"][0]["object_id"]="S2"
            with self.assertRaises(Unsupported):
                self.link(*args)
            self.assertFalse(self.link.used)
