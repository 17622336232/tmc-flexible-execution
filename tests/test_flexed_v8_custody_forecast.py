"""A probability is a price input, not an actual reading."""
from csv import DictReader
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from research.flexed_v8.release_count import estimate,LastReading,condition_services
from research.flexed_v8.conditional_choice import support
from test_flexed_v8_position import prepared


def fixture():
    w,options=prepared()
    options=dict(options,min_rows=4,require_write=True)
    facts=dict(S1=False,S2=True,S3=False)
    model=LastReading(w.book.schema,w.plan.order,estimate(
       [(False,True,False,False)]*6,"total"))
    # Four false camera responses release a follow-up. Half return quickly.
    rows=[dict(n=1,field="blocked",status="complete",duration=2. if i<2 else 6.,
                write_s=1.,block=str(i),outcome=[i>=4]) for i in range(8)]
    rows.append(dict(n=1,field="blocked",status="unavailable",duration=6.,
                     write_s=1.,block="other",outcome=[]))
    return w,options,facts,rows,model


def revise(w,options,facts,rows,model,age=0.):
    a,_=support(w.plan,facts,w.group,"blocked",rows,age,options)
    b,message=condition_services(a,rows,w.plan,w.book.schema,w.group,facts,
                                  "blocked",model,options)
    return a,b,message


class Frozen(TestCase):
    def test_rate_does_not_reverse_the_elapsed_clock(self):
        items=fixture()
        a,b,msg=revise(*items,age=2.)
        q=msg["next_read"]
        self.assertAlmostEqual(q["prior"],.5)
        self.assertAlmostEqual(q["before_age_adjustment"],1./3.)
        p=items[-1].forecast.probability((False,True,False))
        self.assertAlmostEqual(q["conditioned"],p)
        self.assertAlmostEqual(q["surviving"],p/(p+2.*(1-p)))
        self.assertGreater(q["surviving"],0.)
        self.assertEqual(set(a),set(b))
        for k in a:
            self.assertAlmostEqual(sum(x.weight for x in a[k]),sum(x.weight for x in b[k]))
            for x,y in zip(a[k],b[k]):
                self.assertEqual(replace(y,weight=x.weight),x)
                if x.status!="complete":
                    self.assertEqual(x,y)

    def test_unsupported_states_keep_the_registered_policy(self):
        w,opt,f,rows,m=fixture()
        for args in ((w,dict(opt,require_write=False),f,rows,m),
                     (w,opt,dict(f,S2=None),rows,m),
                     (w,opt,dict(f,S2=False),rows,m),
                     (w,opt,dict(f,S4=True),rows,m),
                     (w,opt,f,rows,replace(m,sites=m.sites[::-1])),
                     (w,opt,f,rows,replace(m,schema=None)),
                     (w,opt,f,rows,replace(m,forecast=None)),
                     (w,opt,f,rows,replace(m,forecast=replace(m.forecast,counts=(1,)*4)))):
            a,b,msg=revise(*args)
            self.assertIs(a,b)
            self.assertEqual(msg,{})
        a,b,msg=revise(w,opt,f,rows[4:],m)
        self.assertIs(a,b)
        self.assertEqual(msg["count_update"],"incomplete-support")

    def test_the_frozen_assignment_is_explicit(self):
        def data(tag):
            with Path("docs/FLEXED_V8_RETURN_"+tag+".csv").open() as f:
                return list(DictReader(f))
        rows=data("PAIRS")
        released=[v for v in rows if v["computed"]=="True"]
        self.assertEqual(len(rows),70)
        self.assertEqual(len(released),32)
        self.assertTrue(all(x["same_flight"]==x["same_order"]==x["complete"]=="True"
                            and x["same_actual_footprint"]==x["same_decision"]=="True" for x in rows))
        self.assertTrue(all(v["clock"]!="no-window" for v in released))
        support=data("SUPPORT")
        self.assertTrue(all(v["finished_before"]=="True" and int(v["source"])<int(v["template"])
                            for v in support if v["prospective"]=="False"))
        self.assertEqual(len(data("ERRORS")),4)
        self.assertEqual(len(data("PRICES")),28)
        self.assertFalse(any("actual" in r for r in data("PRICES")))
