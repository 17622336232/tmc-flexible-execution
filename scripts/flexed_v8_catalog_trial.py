"""Fix a previously compiled history before sampling the deployment clock."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from scripts import flexed_v8_catalog_fit as fit
from scripts import flexed_v8_shift_trial as environment
from scripts.flexed_v8_catalog_fit import past,prepared,train,method,shifts
from scripts.flexed_v8_slot_series import run,digest,sealed,identity
from scripts.flexed_v8_chronology import context

TARGET = train.HOME / "earlier-eval.jsonl"
FUTURE = {"base":shifts.REGIMES, "single-slow":shifts.REGIMES[1:],
          "group-slow":shifts.REGIMES[1:]}
NORMAL = "unshifted"


@lru_cache(None)
def register():
    # Construct both immutable price sheets before examining deployment
    # timings. schedule() never receives a callable into the clock server.
    return {cut:fit.fit(cut)[0] for cut in fit.PRESSURES}


def tasks():
    register()
    for j,location in enumerate(environment.probe.positions()):
        for i,key in enumerate(environment.held()):
            options = [(old,now) for old,future in FUTURE.items() for now in future]
            for k in range(len(options)):
                old,now = options[(j+i+k)%len(options)]
                yield location + (now+"/"+key,old)
    for job in context(87)[2]:
        yield job[:-1]+(NORMAL,)


def signature():
    return sha256((fit.software()+digest(Path(__file__))+environment.signature()+
        "".join(fit.sources(c)+digest(fit.target(c)) for c in fit.PRESSURES)).encode()).hexdigest()


def schedule(sheet):
    # The object is frozen and contains only historical contracts and
    # prices. There is no per-job key or future schedule argument.
    select = prepared.opener(fit.software(),catalog=sheet)
    def active(*args,profile=None,intervention=None,**kwargs):
        if profile or intervention:
            raise ValueError("Cannot override the sealed controller")
        return select(*args,**kwargs)
    return active


def evaluate(job):
    mode = job[-1]
    if mode==NORMAL:
        sheet = register()[87]["base"]
        with past.without_opening_clock():
            result = environment.nx.execute(job,train.original_charge,schedule(sheet))
    else:
        sheet = register()[80][mode]
        with patch.object(method,"quote",schedule(sheet)),past.without_opening_clock():
            result = train.execute(job,environment.charge)
    first = result["initial"]
    if first.get("historical") and first.get("training_source") != sheet.observed:
        raise ValueError("Mismatched calibration at dispatch")
    return dict(result,input_history=sheet.observed)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--stop-after",type=int)
    a = p.parse_args()
    run(TARGET,tasks,evaluate,signature,a.workers,a.stop_after)
