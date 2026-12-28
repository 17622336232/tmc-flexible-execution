"""Run an opportunity-aware variant in the isolated event simulator."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import gc
from scripts import flexed_v8_window_bound as policy
from scripts import flexed_v8_slot_controls as controls
from scripts.flexed_v8_slot_controls import lab,MaterialWork,monitor,digest
from scripts.flexed_v8_custody_prior import observations

LOCK="b1149ed4f4d58ef291018988cad8156646dbf0adad012a1d0671773014a52236"
MODES=("maximum","conditional")


@lru_cache(None)
def history():
    banks={}
    for cfg,menus,*_ in lab.sim.parameters(80).values():
        schema=menus["flexed"].settings["inspection"]
        values=tuple(observations(schema,80))
        if schema in banks and banks[schema]!=values:
            raise ValueError("Time-varying prior")
        banks[schema]=values
    return banks


def signature():
    if digest(Path("docs/FLEXED_V8_EARLY_RELEASE.md"))!=LOCK:
        raise ValueError("Unregistered window study")
    return sha256((LOCK+controls.signature()+digest(Path(__file__))+digest(Path(policy.__file__))).encode()).hexdigest()


def tasks():
    history()
    for i,v in enumerate(lab.tasks()):
        if v[-1]=="responsive":
            for j in range(len(MODES)):
                yield v[:-1]+(MODES[(i+j)%len(MODES)],)


def evaluate(job):
    mode=job[-1]
    if mode not in MODES:
        raise ValueError("Unknown treatment")
    events=[]
    # Move cleanup of the previous simulated mission outside the next
    # robot's decision. Workers and time budgets are kept unchanged.
    gc.collect(0)
    gc.collect(1)
    with patch.object(MaterialWork,"quote",monitor(MaterialWork.quote,events)), \
         patch.object(policy.first,"consider",policy.proposal(mode,history())):
        r=lab.evaluate(job[:-1]+("responsive",))
    return dict(r,arm=mode,quotes=events,limited=sum(q["window"] for q in events))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("target",type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    lab.series.run(a.target,tasks,evaluate,signature,a.workers)
