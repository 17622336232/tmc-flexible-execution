"""Check actual closed-loop releases, omitted answers and final confirmation."""
from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from scripts import flexed_v8_mobile_repair_loop as actor


def missed(items,delay=0.,bits=(True,)*6,arm="without-history",history=None,details=True,*,pair_motion=False):
    """Erase only authorized fields already requested by this execution."""
    pending=Counter(items)
    class Erase(actor.Answers):
        def request(self,prompt,data,images):
            reply=super().request(prompt,data,images)
            if not reply.get("records"):
                return reply
            keep=[]
            for row in reply["records"]:
                k="D"+row["object_id"][1:]
                if "asset_id" not in row["facts"] or not pending[k]:
                    keep.append(row)
                    continue
                pending[k]-=1
                del self.done[k]
                self.bursts.append(self.answers.pop(k))
            if len(keep)==len(reply["records"]):
                return reply
            # The scripted model requests all missing items in descending
            # cabinet order. Only previously released details are considered.
            due=["D"+k[1:] for k in reversed(actor.SITES) if self.done.get(k) is True]
            goal=next(k for k in list(actor.SITES)+due+["H"] if k not in self.done)
            action=(dict(type="record") if data["geometry"]["station"]==goal else
                    dict(type="move",goal=goal))
            return dict(action=action,records=keep)
    with patch.object(actor,"Answers",Erase):
        return actor.episode(bits,0,delay=delay,details=details,history=history,arm=arm,pair_motion=pair_motion)


class MultipleReleasedIDs(TestCase):
    def test_first_second_both_and_later(self):
        for pattern in (("D6",),("D5",),("D6","D5"),("D6","D6","D6"),
                        ("D6","D5","D6"),("D5","D3","D1"),("D6","D4","D2")):
            with self.subTest(pattern=pattern):
                trace=missed(pattern)
                self.assertEqual(trace["omitted"],len(pattern))
                self.assertTrue(trace["delivered"],trace)
                self.assertEqual(trace["sent"],11+len(pattern))
                self.assertEqual(trace["route"][-1],"H")

    def test_more_than_registered_allowance_never_fakes_success(self):
        trace=missed(("D6","D5","D4","D3"))
        self.assertFalse(trace["delivered"])
        self.assertLessEqual(trace["sent"],14)

    def test_when_a_direct_transfer_is_rejected_by_the_schedule(self):
        trace=missed(("D1","D1","D1"),delay=.055,bits=(True,False,False,False,False,True))
        self.assertTrue(trace["delivered"],trace)
        self.assertTrue(trace["advances"])
def stress():
    """All 84 multisets of zero through three losses, including repeated IDs."""
    from itertools import combinations_with_replacement
    output=[]
    for n in range(4):
        for losses in combinations_with_replacement(tuple("D"+str(i) for i in range(1,7)),n):
            output.append(dict(omissions=losses,**missed(losses)))
    return output


if __name__=="__main__":
    from argparse import ArgumentParser
    from pathlib import Path
    from research.flexed_v8 import detail_pair
    from research.flexed_v8.history import digest
    from scripts.flexed_v8_diagnostics import write
    parser=ArgumentParser(description="Synthetic model, direct steps, no timing scores.")
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    data=stress()
    write(a.out,dict(events=data,implementation=digest(Path(detail_pair.__file__)),
        experiment=digest(Path(__file__)),test_actor=digest(Path(actor.__file__))))
    print("attempts",len(data),"delivered",sum(x["delivered"] for x in data),
          "all losses reached",sum(len(x["omissions"])==x["omitted"] for x in data))
