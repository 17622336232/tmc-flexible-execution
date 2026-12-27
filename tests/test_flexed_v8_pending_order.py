"""Identity changes cannot break pairs or alter a forecast's information."""
import csv
from collections import Counter
from pathlib import Path
from unittest import TestCase
from research.flexed_v8.experience import Sample,windows
from scripts.flexed_v8_pending_order import labellings,rename
from scripts.flexed_v8_approach_report import boundaries,relabelled


class Windows(TestCase):
    def test_whole_block(self):
        x=[Sample(str(j),str(j//2),j+1,(j%2,),"unresolved" if j==0 else "complete",
                   .25 if j%2 else .75) for j in range(8)]
        start=windows(x,n=8)
        def shape(g):
            return sorted(Counter(z.block for z in g).values())
        for i,order in labellings(z.block for z in x):
            model=rename(x,order,n=8)
            self.assertEqual(model["empirical"],x)
            self.assertEqual(model["slow"],start["slow"])
            for k,g in model.items():
                if k.startswith("blocks-"):
                    self.assertEqual(shape(g),shape(start[k]))
                    for a,b in zip(g[::2],g[1::2]):
                        self.assertEqual(a.block,b.block)
                        self.assertEqual(a.weight+b.weight,1.)
                        self.assertIs(a,x[int(a.key)])
            if not i:
                self.assertEqual(start,model)

    def test_distinct_labels(self):
        for n in range(4,12):
            mappings=list(labellings(range(n)))
            self.assertEqual(len(mappings),min(n,8)+1)
            self.assertEqual(len({tuple(v.items()) for _,v in mappings}),len(mappings))
        x=[Sample(str(j),str(j),j+1,()) for j in range(4)]
        with self.assertRaises(ValueError):
            rename(x,dict.fromkeys((s.block for s in x),"too few"))
        with self.assertRaises(ValueError):
            rename(x+x,{s.block:s.block for s in x})

    def test_no_oracle_threshold(self):
        def row(action,t):
            return dict(elapsed=t,decisions_live=[dict(selected=action,stage="pending",
                group=["S4"],options=["P-defer","G-defer","G-defer-known"])])
        def one(hide=False):
            return dict(stay=row("W",11.),arrive=row("W" if hide else "G",12.),
                    commit=row("G",10.),photo=row("P",13. if hide else 9.),flexed=row("W",11.))
        q={("test",2,"10","","fast",0):one(True)}
        self.assertTrue(all(r["crossover"] is None for r in boundaries(q)))
        q["test",2,"11","","fast",0]=one()
        x={r["arm"]:r["crossover"] for r in boundaries(q)}
        self.assertEqual(x,{"stay":.5,"arrive":None,"commit":.75})
        with self.assertRaises(ValueError):
            list(relabelled([],q))

    def test_coverage(self):
        def rows(name):
            f=Path(__file__).resolve().parents[1]/"docs"/("FLEXED_V8_WINDOW_"+name+".csv")
            with f.open() as fd:
                return list(csv.DictReader(fd))
        coverage=rows("COVERAGE")
        self.assertEqual(sum(int(r["full"]) for r in coverage),732)
        self.assertEqual(sum(int(r["competing"]) for r in coverage),159)
        scope=rows("LABELS")
        self.assertEqual(sum(int(r["cases"]) for r in scope),159)
        self.assertEqual(sum(int(r["quotes"]) for r in scope),1083)
        self.assertTrue(all(float(r["ms_max"])<40 for r in scope))
        self.assertEqual(sum(int(r["changed"]) for r in scope),66)
        self.assertEqual({r["task"] for r in scope if int(r["changed"])},{"83"})
