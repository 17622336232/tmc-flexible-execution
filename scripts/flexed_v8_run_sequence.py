"""Exact forward propagation of a two-state, non-oracular controller.

Every state transition is applied *after* charging the realized task.
This module accepts neither a simulator object nor a dialogue client.
"""
from math import fsum
from statistics import mean
from collections import defaultdict


def orders(roles):
    roles = tuple(roles)
    if len(roles)<3 or len(set(roles))!=len(roles):
        raise ValueError("Need distinct tasks")
    for direction in (1,-1):
        for start in range(len(roles)):
            yield tuple(roles[(start+direction*i)%len(roles)] for i in range(len(roles)))


def evolve(sequence, conditions, results):
    if len(sequence)!=len(conditions) or not sequence:
        raise ValueError("Incomplete time path")
    alarm = 0.
    for index,(task,regime) in enumerate(zip(sequence,conditions),1):
        normal,shifted = (results[task,regime,hot] for hot in (False,True))
        if set(normal)!=set(shifted) or any(not (0<=x["next"]<=1+1.e-10) for x in (normal,shifted)):
            raise ValueError("Unknown transition")
        # Only previous activations may affect the current costs.
        paid = {k:fsum(((1-alarm)*normal[k],alarm*shifted[k])) for k in normal}
        yield dict(position=index,task=task,active=alarm,**paid)
        alarm = min(1.,paid["next"])


def summarize(groups):
    columns = ("total","wait","calls","failure","active","next","grouped")
    return {name:mean(row[name] for row in groups) for name in columns}
