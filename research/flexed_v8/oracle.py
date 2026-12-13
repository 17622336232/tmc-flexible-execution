"""Small independent reference schedules. Does not call FlexED's feasibility code."""
import itertools as it
from math import inf


def enumerate_suffix(spec, early):
    """Exact over the fixed common prefix and all suffix orders on two resources.

    Under equal job durations, a makespan-optimal schedule for a fixed order
    is left-shifted. Here validity is measured at the read's start. The optional
    correction service is serialized before conditional work by the protocol.
    """
    s=spec
    if not set(early)<=set(s.early) or len(set(early))!=len(early):
        return inf
    worst=0.
    for bits in it.product(("N","Y","?N","?Y") if s.uncertain else ("N","Y"),repeat=s.jobs):
        demand=[j for j,k in enumerate(bits) if k[-1]=="Y"]
        if s.exclusive and len(demand)>1:
            continue
        repairs=sum(k[0]=="?" for k in bits)
        if repairs+len(demand)>s.max_sends:
            return inf
        best=inf
        release=s.reveal+s.setup+s.repair*repairs
        for order in it.permutations([j for j in demand if j not in early]):
            times={j:s.ready+(i+1)*s.exposure for i,j in enumerate(early)}
            depart=max(s.ready+len(early)*s.exposure,release)
            for j in order:
                depart+=s.exposure
                times[j]=depart
            for reads in it.permutations(demand):
                slot=release
                for j in reads:
                    start=max(slot,times[j])
                    if start-times[j]>s.expires:
                        break
                    slot=start+s.read
                else:
                    finish=max(slot,depart+s.home)
                    work=s.ready+s.exposure*len(times)+s.home
                    if work+(finish-work)*s.hold+s.reserve<=s.max_energy:
                        best=min(best,finish)
        worst=max(worst,best)
    return worst


def revelation_game(reveal=5, deadline=6, exposure=4):
    """Exhaustive one-camera game, one of two exposures will be needed.

    Before revelation the first action is identical in both worlds. After
    revelation the action can depend on the actual result.
    """
    options=[]
    for start in range(reveal+1):
        for target in (0,1):
            ends=[]
            for actual in (0,1):
                if start>=reveal:
                    ends.append(start+exposure)
                elif target==actual:
                    ends.append(start+exposure)
                else:
                    ends.append(max(reveal,start+exposure)+exposure)
            options.append(ends)
    causal=min(max(pair) for pair in options)
    clairvoyant=max(min(pair[i] for pair in options) for i in (0,1))
    return dict(causal_best=causal,clairvoyant_best=clairvoyant,
                feasible=causal<=deadline,per_branch=clairvoyant<=deadline)
