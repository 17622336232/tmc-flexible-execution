"""Real execution of the alarm state in the controlled event instrument."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from scripts import flexed_v8_recent_fit as hot
from scripts import flexed_v8_catalog_trial as normal
from scripts.flexed_v8_catalog_trial import method,train,past,run,digest,environment

TARGET = train.HOME/"updated-single01.jsonl"


def signature():
    return sha256((hot.signature()+digest(hot.TARGET)+digest(Path(__file__))+
                  environment.signature()+digest(Path(normal.__file__))).encode()).hexdigest()


def tasks():
    hot.compiled()
    for location in environment.probe.positions():
        for c in environment.held():
            for now in ("group-slow","single-slow"):
                yield location+(now+"/"+c,"alarm")


def evaluate(job):
    sheet = hot.compiled()[0]
    with patch.object(method,"quote",normal.schedule(sheet)),past.without_opening_clock():
        row = train.execute(job,environment.charge)
    if row["initial"].get("historical") and row["initial"]["training_source"]!=sheet.observed:
        raise ValueError("Wrong historical rate")
    return dict(row,input_history=sheet.observed)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    args = p.parse_args()
    run(TARGET,tasks,evaluate,signature,args.workers)
