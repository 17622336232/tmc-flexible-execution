"""Exercise only the task strata with an additional historical contract."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from scripts import flexed_v8_template_bank as bank
from scripts import flexed_v8_catalog_trial as prior
from scripts.flexed_v8_catalog_trial import train, past, method, environment, run, digest

TARGET = train.HOME/"candidates-deploy.jsonl"


@lru_cache(None)
def changes():
    # This is a stratum of the experiment, never a policy feature.
    return frozenset(row["task"] for row in bank.extended()[1])


def tasks():
    affected = changes()
    for job in prior.tasks():
        if job[0] in affected and job[-1] != prior.NORMAL:
            yield job


def signature():
    key = bank.signature()+digest(bank.OUTPUT)+prior.signature()+digest(prior.TARGET)+digest(Path(__file__))
    return sha256(key.encode()).hexdigest()


def execute(job):
    sheet = bank.extended()[0][job[-1]]
    policy = prior.schedule(sheet)
    with patch.object(method,"quote",policy),past.without_opening_clock():
        row = train.execute(job,environment.charge)
    return dict(row,input_history=sheet.observed)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    run(TARGET,tasks,execute,signature,a.workers)
