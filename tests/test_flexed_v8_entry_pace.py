"""Network signals are already known. Commands, grades and current outputs are not."""
import unittest
from dataclasses import replace
from scripts.flexed_v8_entry_pace import (opening,Context,Series,eligible,predict,prefix,
                                         evaluate,report,group_mean)


def trace(n,*,length=4,width=1,tls=1.,delay=3.,role="reading"):
    c=Context(n,"candidate",role,width,(0.,tls,tls+.01,tls+5.),10*n,10*n+1,"campus")
    return Series(c,((tls+.1,tls+delay),)*length)


class EntryTest(unittest.TestCase):
    def test_unfinished_opening_has_no_signal(self):
        t=dict(dispatched_monotonic_seconds=1,return_monotonic_seconds=9,
               connection_phase_seconds=dict(tls=1.,submitted=1.1))
        self.assertFalse(opening(t))
        self.assertEqual(opening(dict(t,output={"ok":1})),(0.,1.,1.1,8.))
        with self.assertRaises(ValueError):
            opening(dict(t,output={"ok":1},return_monotonic_seconds=2))

    def test_only_completed_and_disjoint(self):
        c=trace(8).context
        earlier=trace(7)
        history=[trace(1),trace(2,length=1),trace(3,width=4,length=1),trace(4,role="blocked"),
                 trace(5),trace(6),replace(earlier,context=replace(earlier.context,end=c.start)),
                 trace(8),trace(9)]
        past=eligible(history,c,0)
        self.assertEqual(set(past),{1,2,5,6})
        self.assertTrue(predict(past,c.opening))
        self.assertFalse(predict(eligible(history,c,1),c.opening))

    def test_block_median_and_clipping(self):
        start=trace(6,tls=2.)
        earlier=[trace(1,delay=40.)]*7+[trace(i) for i in range(2,5)]
        pred=predict(eligible(earlier,start.context,0),start.context.opening)
        self.assertEqual(pred["archive"],(1.1,4.,False))
        self.assertEqual(pred["tls"],(2.1,5.,False))
        self.assertEqual(predict(eligible(earlier,start.context,0),(0,1,1,1))["total"],(0,0,True))

    def test_prefix_not_repaired(self):
        ok=dict(scope="instrument",status="complete",duration=2.,write_s=1.)
        self.assertEqual(prefix(1,[ok,ok]),((1.,2.),))
        for fail in (dict(status="timeout"),dict(scope="controller"),dict(write_s=None)):
            self.assertEqual(prefix(3,[ok,dict(ok,**fail),ok]),((1.,2.),))

    def test_last_leg_and_insufficient_foreground(self):
        earlier=[trace(n) for n in range(1,5)]
        rows=list(evaluate(earlier+[trace(5,tls=2.),trace(6,length=3)],{"campus":(5.,5.,5.)}))
        full,=[x for x in rows if x["metric"]=="foreground"]
        self.assertEqual(full["layout"],5)
        self.assertAlmostEqual(full["observed"],5.+3*2.1)
        self.assertAlmostEqual(full["tls"],full["observed"])
        self.assertAlmostEqual(full["archive"],4.+3*1.1)
        self.assertTrue(list(report(rows)))
        later=[trace(n,tls=4.,delay=20.) for n in range(7,16)]
        extra=list(evaluate(later+earlier+[trace(5,tls=2.)],{"campus":(5.,5.,5.)}))
        self.assertEqual(extra[:9],rows[:9])

    def test_equal_layouts(self):
        def r(n,m,y):
            return dict(layout=n,method=m,y=y)
        rows=[r(1,"a",1)]*4+[r(1,"b",3),r(2,"c",6)]
        self.assertEqual(group_mean(rows,lambda v:v["y"]),4.)
