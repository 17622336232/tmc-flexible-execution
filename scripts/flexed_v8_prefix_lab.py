"""Use the resumable mission lab with the same controller hook on all tasks."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from scripts import flexed_v8_mission_lab as lab
from scripts import flexed_v8_prefix_cost as pricing
from scripts import flexed_v8_prefix_evidence as evidence

original_version=lab.release
original_run=lab.evaluate


@lru_cache(None)
def certified():
    return evidence.book()


def version(candidate,stamp,exact):
    files=[Path(x) for x in (__file__,lab.__file__,pricing.__file__,evidence.__file__)]
    labels=[original_version(candidate,stamp,exact),evidence.LOCK,*map(lab.digest,files)]
    return sha256("|".join(labels).encode()).hexdigest()


def evaluate(item):
    log=[]
    def extension(*args,**kwargs):
        q=pricing.decide(*args,**kwargs,cuts=certified())
        log.append(dict(initial=q.get("previous_reason",q["why"]),decision=q["why"],
              branch=q.get("alternative"),width=q["selected"],detail=q.get("prefix"),
              risk=q.get("scores",{}).get("together",{}).get("risk_delta"),
              gain=q.get("scores",{}).get("together",{}).get("gain_s")))
        return q
    with patch.object(lab.paired,"decide",extension):
        row=original_run(item)
    if len(log)>1:
        raise ValueError("Duplicate opening decision")
    return dict(row,pricing=log[0] if log else {})


def run(label,candidate,workers,full):
    # The complete evaluator has no access to the real provider. Use the
    # exact same study with a new manifest. Never write to an old series.
    certified()
    with patch.object(lab,"release",version),patch.object(lab,"evaluate",evaluate):
        lab.run(label,candidate,workers,full=full)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("--candidate",choices=lab.CANDIDATES,default="empirical")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    run(args.label,args.candidate,args.workers,args.full)
