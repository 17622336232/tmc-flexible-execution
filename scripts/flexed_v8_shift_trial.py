"""Later timing blocks, three synthetic stresses and two native program rivals.

This is a local simulator, with deterministic primary results and no live client.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from scripts import flexed_v8_shift_prices as prices
from scripts import flexed_v8_next_trial as starts
from scripts.flexed_v8_next_trial import nx
from scripts.flexed_v8_shift_prices import probe, method, train, digest, sealed, run

TARGET = train.HOME / "whole08.jsonl"
MODES = ("flexed", "stream", "survey", "srdrone", "typefly")
ordinary = probe.clock


@lru_cache(None)
def held():
    records = {}
    for k, (role, singles, four) in probe.timings().items():
        origin = int(k.split("-")[1])
        if origin <= 80:
            continue
        if origin != role or len(singles) != 4:
            raise ValueError("Unmatched timing record")
        records[k] = role, singles, four
    if Counter(x[0] for x in records.values()) != Counter({83:2,85:1,86:2}):
        raise ValueError("Incorrect held clock support")
    return records


def charge(task, name, group, past):
    regime, key = name.split("/")
    _, singles, four = held()[key]
    previous = tuple(q for a in past for q in a)
    offset = len(previous)
    charged = previous + tuple(group)
    if (group[0].startswith("S") and (len(group)==1 or len(group)==4 and offset==0)
            and charged == probe.source.PREFIX[:len(charged)]):
        duration, write = four if len(group)==4 else singles[offset]
    else:
        duration, write, _ = ordinary("ordinary", task, group, past)
    return prices.shift(duration, write, regime, group)


@lru_cache(None)
def runtime():
    return sha256((nx.runtime() + prices.LOCK + digest(Path(prices.__file__)) +
                   digest(Path(__file__))).encode()).hexdigest()


@lru_cache(None)
def offers():
    # Verify only a fixed public prefix, stopped before the first reading.
    # Earlier training jobs did not store these extra keys. The complete
    # older contract is reconstructed here for that exact environment.
    profiles, _, _ = prices.estimates()
    result = {key:{} for key in prices.REGIMES}
    for n in sorted(train.histories()[1]):
        with patch.object(nx, "runtime", return_value=runtime()):
            a = starts.start(80,n)
            b = starts.start(80,n,"1111")
        if a is None or a != b or a.runtime != runtime():
            raise ValueError("No common reconstructed starting state")
        for tag in prices.REGIMES:
            result[tag][a.intent] = nx.guard.bind(a, profiles[tag,a.intent])
    if any(len(v) != 6 for v in result.values()):
        raise ValueError("Unexpected intent collision")
    return result


def signature():
    return sha256((prices.signature() + runtime() + digest(prices.TARGET) +
                   digest(Path(starts.__file__)) + repr(held())).encode()).hexdigest()


def tasks():
    offers()
    for i, loc in enumerate(probe.positions()):
        for k, clock in enumerate(held()):
            for c, regime in enumerate(prices.REGIMES):
                for j in range(len(MODES)):
                    yield loc + (regime+"/"+clock, MODES[(i+k+c+j)%len(MODES)])


def evaluate(job):
    mode = job[-1]
    if mode in ("srdrone", "typefly"):
        with patch.object(probe, "clock", lambda name,n,qs,prior:charge(n,name,qs,prior)):
            return probe.evaluate(job)
    # The evaluator supplies the policy with a precomputed price table
    # only. The table represents the *past* in a persistence scenario.
    # No future clock, intervention label or observed answer enters it.
    if mode == "flexed":
        decide = nx.guard.dispatch(offers()[job[-2].split("/")[0]], runtime())
    else:
        decide = nx.forced(mode, runtime())
    def opening(*args, profile=None, intervention=None, **kwargs):
        if profile is not None or intervention is not None:
            raise ValueError("Unregistered treatment")
        return decide(*args, **kwargs)
    with patch.object(method, "quote", opening):
        return train.execute(job, charge)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--stop-after",type=int)
    a = p.parse_args()
    run(TARGET, tasks, evaluate, signature, a.workers, a.stop_after)
