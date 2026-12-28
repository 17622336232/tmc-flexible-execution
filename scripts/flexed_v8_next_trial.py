"""Compare two incumbent choices with the independently priced policy."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from scripts.flexed_v8_slot_series import run, digest
from scripts import flexed_v8_next_prices as nx
from unittest.mock import patch
import gc


TARGET = nx.train.HOME / "whole06.jsonl"
MODES = ("flexed", "stream", "survey")


def start(cut,n,m="0100"):
    class Observed(Exception):
        pass
    def before(*args, **kw):
        q = nx.guard._STANDARD(*args, intervention="survey", instrument=nx.sensor, **kw)
        key = nx.guard.certificate(*args,q, runtime=runtime, instrument=nx.sensor)
        raise Observed(key)
    gc.collect(0)
    gc.collect(1)
    runtime = nx.runtime()
    job = (n,m,"0100" if n in nx.lab.sim.CAMPUS else "", "ordinary","flexed")
    with patch.object(nx.chrono.paired_choice,"first_batch",before):
        try:
            if cut == 80:
                nx.lab.sim.trial(job, None, table=nx.lab.sim.parameters(80))
            elif cut == 87:
                nx.late.cell(job)
            else:
                raise ValueError("Unsupported history")
        except Observed as obs:
            return obs.args[0]
    raise ValueError("Missing uncommitted opening")


@lru_cache(None)
def matched():
    models, _, _ = nx.calibrated()
    observations = []
    offers = {}
    for n in sorted(nx.bank()[1]):
        older = start(80, n)
        current = start(87, n)
        duplicate = start(87, n, "1111")
        if not current or not older or current != duplicate:
            raise ValueError("Deployment changed with a hidden trigger")
        tag, profile = models[current.intent]
        if tag != nx.guard.stamp(current):
            raise ValueError("Different executable history or proof")
        offer = nx.guard.bind(current, profile)
        opt = nx.late.programs(n)[0][1]["flexed"].settings["policy"]
        old_vote = nx.guard.select(older, offer, opt)
        current_vote = nx.guard.select(current, offer, opt)
        if old_vote["why"] != "different-context" or current_vote["why"] == "different-context":
            raise ValueError("Failed to separate two price schedules")
        observations.append(dict(task=n, opening=nx.late.ASSIGN[n],
            intent_equal=older.intent == current.intent, prices_equal=older.prices == current.prices,
            same_hidden=current == duplicate, substituted=old_vote["why"],
            own=current_vote["selected"]))
        offers[current.intent] = offer
    return offers, observations


def tasks():
    matched()
    for i, job in enumerate(nx.chrono.context(87)[2]):
        for j in range(len(MODES)):
            yield job[:-1] + (MODES[(i+j)%len(MODES)],)


def signature():
    return sha256((nx.signature() + digest(Path(__file__)) + digest(nx.TARGET)).encode()).hexdigest()


def evaluate(job):
    name = job[-1]
    if name == "flexed":
        decide = nx.guard.dispatch(matched()[0], nx.runtime())
    else:
        decide = nx.forced(name, nx.runtime())
    return nx.execute(job, nx.train.original_charge, decide)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(TARGET, tasks, evaluate, signature, args.workers)
