"""Deterministic interventions at the same joint-certificate boundary.

These controls see candidate itineraries, never the current outcome, a
posterior probability, the future clock, or the location of a target.
"""
POLICIES=("necessary","forward-first","local-first")


def permitted(feasible,policy,question):
    if policy not in POLICIES or not question:
        raise ValueError("Unknown waiting control")
    ranked=[]
    for candidate,routes in feasible.items():
        # Every combination first needs an independently executable leg.
        # Do not precommit to a second visit in any of the controls.
        if len(candidate.visits)!=1 or candidate.mode not in ("G","P"):
            continue
        if not routes or any(not path or path[0]!=question for path in routes):
            raise ValueError("Missing continuation")
        target=candidate.visits[0]
        due=all(any(target in batch for batch in p[1:]) for p in routes)
        first=all(len(p)>1 and target in p[1] for p in routes)
        forward=candidate.mode=="G"
        if policy=="necessary" and (not forward or not due):
            continue
        # A survey with multiple backup options keeps the local proposal
        # first. Stable enumeration resolves ties, never the actual answer.
        main=(not forward) if policy!="local-first" else forward
        follow=0 if candidate.follow and not candidate.released_first else (1 if candidate.later else 2)
        ranked.append(((main,not due,follow,not first),candidate))
    return min(ranked,key=lambda v:v[0])[1] if ranked else None
