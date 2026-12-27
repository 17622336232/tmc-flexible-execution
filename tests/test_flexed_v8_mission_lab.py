import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.flexed_v8_mission_lab import staging,append,recovered,manifest,checked_write


class FastOffline(unittest.TestCase):
    def setUp(self):
        self.pool=[("old",(i,b,"",t,"flexed")) for i in range(81,88)
                    for t in ("ordinary","long") for b in ("0000","0010","0100","1111")]
        self.queue,self.size=staging(self.pool)

    def new(self,job):
        p,(n,b,f,t,a)=job
        return dict(period=p,task=n,mask=b,fixture=f,phase=t,arm=a,lab_build="a",
                    actual_requests=0,observed=[("S1","S2")])

    def test_deterministic_prefix(self):
        self.assertEqual(len(self.pool),len(self.queue))
        self.assertEqual(set(self.queue),set(self.pool))
        self.assertEqual(self.size,28)
        self.assertEqual(staging(self.pool[::-1])[0][:self.size],self.queue[:self.size])
        with self.assertRaises(ValueError):
            staging(self.pool+[self.pool[-1]])

    def test_persisted_prefix_can_be_extended(self):
        with TemporaryDirectory() as d:
            path=Path(d)
            k=append(path,0,self.new(self.queue[0]),"a")
            (path/".preparing-test").write_text("{")
            first,code=recovered(path,self.queue,"a")
            self.assertEqual(first[0]["observed"],[["S1","S2"]])
            self.assertEqual(k,code)
            end=append(path,1,self.new(self.queue[1]),code)
            records,last=recovered(path,self.queue,"a")
            self.assertEqual(last,end)
            self.assertEqual(len(records),2)
            with self.assertRaises(ValueError):
                recovered(path,self.queue,"b")
            bad=path/"00000.json"
            v=json.loads(bad.read_text())
            v["data"]["task"]=86
            bad.write_text(json.dumps(v))
            with self.assertRaises(ValueError):
                recovered(path,self.queue,"a")

    def test_no_cross_policy_or_noncontiguous_resume(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            k=manifest("empirical","a",self.queue,self.size,2)
            checked_write(p/"series.json",k)
            with self.assertRaises(ValueError):
                checked_write(p/"series.json",dict(k,candidate="independent"))
            append(p,1,self.new(self.queue[1]),"a")
            with self.assertRaises(ValueError):
                recovered(p,self.queue,"a")
            with self.assertRaises(ValueError):
                append(p,1,self.new(self.queue[0]),"a")
