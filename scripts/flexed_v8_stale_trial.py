"""Bound the value of changing width *after* a slow observation is delivered.

Only valid on the declared ideal simulated 2/3/4-image camera. No live entry.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import gc
from scripts import flexed_v8_template_bank as bank
from scripts import flexed_v8_catalog_trial as source
from scripts import flexed_v8_shift_trial as timing
from scripts.flexed_v8_catalog_trial import run, digest, sealed, identity
from scripts.flexed_v8_compare_checks import issued
import json

LOCK = "a6455634064cc0b02126f3e11b001c9b4a85243263decbc2cccdbf2af69f5e5c"
lab = bank.lab
HOME = bank.train.HOME
RESULT = HOME/"width-after-delivery01.jsonl"
CONDITIONS = ("group-slow","single-slow","isolated")
MODES = ("after-one","after-two","keep")
SITES = timing.probe.source.PREFIX


def signature():
    if digest(Path("docs/FLEXED_V8_STALE_RECEIPT.md")) != LOCK:
        raise ValueError("Different trigger protocol")
    return sha256((LOCK + bank.signature() + digest(bank.OUTPUT) + digest(Path(__file__))
                   + timing.signature()+digest(Path(source.__file__))).encode()).hexdigest()


@lru_cache(None)
def frozen():
    return bank.extended()[0]["group-slow"]


def tasks():
    frozen()
    for j,loc in enumerate(timing.probe.positions()):
        for i,clock in enumerate(timing.held()):
            for k,phase in enumerate(CONDITIONS):
                modes = MODES if phase=="isolated" else MODES[:2]
                for l in range(len(modes)):
                    yield loc+(phase+"/"+clock,modes[(i+j+k+l)%len(modes)])


def charge(n,phase,group,past):
    stress,clock = phase.split("/")
    if stress not in CONDITIONS:
        raise ValueError("Outside the timing model")
    if len(group) in (2,3) and group[0].startswith("S"):
        prefix = tuple(site for q in past for site in q)
        if not all(len(g)==1 for g in past) or prefix+tuple(group)!=SITES:
            raise ValueError("Unexposed or altered suffix")
        d,u = timing.held()[clock][2]
        extra = timing.prices.EXTRA if stress=="group-slow" else 0.
        if not 0 < u < d <= d+extra <= 48:
            raise ValueError("Unpriced joint response")
        return d+extra,u,int(bool(extra))
    if stress=="isolated":
        paid = any(a.startswith("S") for g in past for a in g)
        stress = "base" if paid else "single-slow"
    return timing.charge(n,stress+"/"+clock,group,past)


def treatment(which):
    if which not in MODES:
        raise ValueError("Invalid time of decision")
    def intervene(archive,receipts,legs,settings,*,mode,instrument):
        matched = {"after-one":1,"after-two":2,"keep":0}[which]
        if instrument!=lab.policy.SIM_CERT or len(receipts)!=matched:
            return dict(selected="keep",why="control",scores={})
        return dict(selected="join",why="first-eligible-control",scores={})
    return intervene


def simulate(job,score):
    gc.collect(0)
    gc.collect(1)
    n,m,f,phase,arm = job
    decisions,ticks,seen,choices = [],[],[],[]
    sheet = frozen()
    planner = source.schedule(sheet)
    def offer(*args,**kw):
        q = planner(*args,instrument=bank.past.SENSOR,**kw)
        decisions.append(q)
        return q
    base = lab.sim.Camera
    camera = lab.sensor(base,n,phase,ticks,seen)
    observer = lab.attach(lab.mixed_work.at_receipt,seen,choices,"responsive",lab.support())
    with patch.object(lab,"charge",charge), patch.object(lab.sim,"Camera",camera), \
         patch.object(lab.mixed_work,"at_receipt",observer),patch.object(lab.policy,"score",score), \
         patch.object(bank.train.paired_choice,"first_batch",offer),bank.past.without_opening_clock():
        row = lab.sim.trial((n,m,f,"ordinary","flexed"),None,table=lab.sim.parameters(80))
    if len(decisions)>1 or row["actual_requests"]:
        raise ValueError("Unexpected request")
    if row["complete"]:
        if len(decisions)!=1 or decisions[0]["selected"]!="each":
            raise ValueError("Unmatched past estimate")
        if n!=84:
            # Before a receipt, the exact same history must be used.
            q = decisions[0]
            if q["why"]!="calculation-limit" and (not q.get("historical") or
                    q["training_source"]!=sheet.observed):
                raise ValueError("Different initial assessment")
        if ([list(g) for g,d,w,h in ticks]!=row["observed"] or len(ticks)+1!=row["calls"]
                or abs(6+sum(t[1] for t in ticks)-row["overlap"]-row["wait"]
                       -row["cpu_hidden_ms"]/1000)>2.e-5):
            raise ValueError("Unreconciled camera")
        issued(json.loads(json.dumps(row,allow_nan=False)))
    return dict(row,phase=phase,arm=arm,initial=decisions[0] if decisions else {},
                clock_receipts=ticks,compression=choices)


def evaluate(job):
    return simulate(job,treatment(job[-1]))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    a = p.parse_args()
    run(RESULT,tasks,evaluate,signature,a.workers)
