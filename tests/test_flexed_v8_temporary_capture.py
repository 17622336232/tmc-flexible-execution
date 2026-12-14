from dataclasses import replace
from unittest import TestCase
from research.flexed_v8.temporary_capture import After,Prefix,price,choose


SAMPLE=After(6.,2.8,.3,2.7,0.,True,True)
P=Prefix(1,False,True)


class Window(TestCase):
    def test_receipt_before_shutter_cannot_pay_for_photo(self):
        self.assertAlmostEqual(price(SAMPLE,"store")["gain"],3.06)
        self.assertAlmostEqual(price(SAMPLE,"approach")["gain"],2.76)
        for remaining in (.01,1.,2.8,2.84):
            x=replace(SAMPLE,left=remaining)
            self.assertFalse(price(x,"store")["shot"])
            self.assertEqual(price(x,"store"),price(x,"approach"))
        self.assertAlmostEqual(price(replace(SAMPLE,left=2.96),"store")["gain"],2.92)

    def test_displacement_timeout_and_undo(self):
        x=replace(SAMPLE,direct=False,displaced=2.,left=3.)
        self.assertAlmostEqual(price(x,"store")["gain"],-4.84)
        self.assertAlmostEqual(price(x,"approach")["gain"],-4.74)
        self.assertAlmostEqual(price(replace(x,settled=False),"store")["gain"],0.)
        self.assertRaises(ValueError,replace,SAMPLE,displaced=.1)
        self.assertRaises(ValueError,replace,SAMPLE,settled=False)
        self.assertRaises(ValueError,replace,SAMPLE,restore=float("nan"))

    def test_no_duplicate_or_other_width_support(self):
        rows=[(i,P,SAMPLE) for i in range(4)]
        self.assertEqual(choose(P,rows)["selected"],"store")
        self.assertEqual(choose(P,rows[:1]*80)["why"],"insufficient-support")
        for p in (replace(P,permission=False),replace(P,occupied=True),replace(P,width=3)):
            self.assertEqual(choose(p,rows)["selected"],"existing")
        self.assertRaises(ValueError,Prefix,1,False,1)
        miss=replace(SAMPLE,direct=False)
        cases=[(i,P,miss if i==0 else SAMPLE) for i in range(4)]
        self.assertEqual(choose(P,cases+[(4,P,miss)])["selected"],"existing")
