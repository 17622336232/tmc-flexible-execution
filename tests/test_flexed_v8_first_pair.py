from pathlib import Path
import csv
import unittest

from scripts.flexed_v8_first_pair import read_channel,limits,threshold,TERMS,digest


def published(name):
    with Path("docs/FLEXED_V8_FIRST_PAIR_"+name+".csv").open() as src:
        return list(csv.DictReader(src))


class FirstPaidChoice(unittest.TestCase):
    def test_phase_does_not_reveal_future(self):
        def cell(a,b,stage):
            return {"W":dict(phase=stage,elapsed=a),"P":dict(phase=stage,elapsed=b)}
        entries=[cell(6.,9.,"x"),cell(6.,4.,"x"),cell(6.,3.,"y"),cell(6.,4.,"y")]
        val=limits(("W","P"),entries,lambda item:1.,"W")
        self.assertEqual(val["one_gain"],1.)
        self.assertEqual(val["clock_gain"],1.25)
        self.assertEqual(val["oracle_gain"],1.75)

    def test_archived_role(self):
        image=dict(label="HISTORICAL photo")
        qs=[dict(image_id="x",field="size",view="D1")]
        data=dict(question_photos=qs,geometry=dict(station="S2"))
        row,=read_channel(data,[image])
        self.assertFalse(row["current"])
        self.assertFalse(row["compact"])
        self.assertEqual(row["station"],"S2")
        compact,=read_channel(dict(instrument=True,question_photos=qs),[image])
        self.assertIsNone(compact["station"])
        self.assertTrue(compact["historical"])
        with self.assertRaises(ValueError):
            read_channel(data,[])

    def test_strict_payment_boundary(self):
        self.assertEqual(threshold(3,-1),("above",.75))
        self.assertEqual(threshold(-3,1),("below",.75))
        self.assertEqual(threshold(0,0),("never",None))
        self.assertEqual(threshold(-1,-1),("always",None))

    def test_reports(self):
        self.assertEqual(digest(Path("docs/FLEXED_V8_FIRST_PAIR_PROTOCOL.md")),TERMS)
        a=published("PAIRS")
        self.assertEqual(len(a),208)
        self.assertEqual([sum(int(r[k]) for r in a) for k in
                 ("onward","remote","unmatched","thin")],[60,15,7,4])
        self.assertTrue(all(int(r["remote"])<=min(int(r["first"]),int(r["onward"])) for r in a))
        cells=published("COST")
        self.assertEqual(sum(int(r["cells"]) for r in cells
                  if r["phase"]=="all" and r["weight"]=="design"),1400)
        self.assertTrue(all(int(r["cells"])==int(r["complete"]) for r in cells))
        for r in published("FLEET"):
            self.assertTrue(float(r["one_gain"])<=float(r["clock_gain"])<=float(r["oracle_gain"]))
        for r in published("LIMIT"):
            self.assertAlmostEqual(float(r["auto_s"])-float(r["known_all_s"]),float(r["oracle_gain"]),5)

    def test_missing_positions_and_timeouts_survive(self):
        frames=published("INPUT")
        self.assertEqual(sum(int(r["count"]) for r in frames),617)
        detail=[r for r in frames if r["kind"]=="D"]
        self.assertEqual(sum(int(r["count"]) for r in detail),205)
        self.assertEqual(sum(int(r["count"]) for r in detail if r["state"]=="retained"),1)
        self.assertTrue(any(r["error"]=="True" and r["state"]=="unknown-station" for r in frames))
