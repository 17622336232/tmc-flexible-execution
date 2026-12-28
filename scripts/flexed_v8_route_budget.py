"""Branch-aware upper bounds for the static four-site event instrument.

No point estimate can establish permission. Compile from the visible task and
the declared graph. Check return from every movement boundary. This is not a
certificate for unmeasured real flight, energy, speed or a future GPT answer.
"""
from dataclasses import dataclass
from itertools import product
from math import isfinite

from research.flexed_v8.proof import Load, Segment, Limits, certify
from scripts.flexed_v8_obligation_loop import POSITIONS, Flow, check

INDEX = ("H",)+tuple(s+str(i) for s in "SD" for i in POSITIONS)


def requirements(card, lead):
    """A pre-response overapproximation, never the realized set."""
    if not card.separate:
        yield ()
        return
    rank = card.goal.rank
    ranking = rank and card.source(rank[0]) == lead
    local = any(card.source(k)==lead for k,_,_ in card.goal.tests)
    if not (ranking or local):
        yield POSITIONS
        return
    for flags in product((0,1),repeat=4):
        if not ranking or local or any(flags):
            yield tuple(i for i,taken in zip(POSITIONS,flags) if taken)


def named(card, plan, flow):
    """Worst support at every hit. Keep the search-without-hit return too."""
    steps = flow.pending_choices or (plan,)*4
    more = len(card.fields("S"))>1
    for hit in (None,)+POSITIONS:
        stop = hit or 4
        attempts = stop + (more + int(card.separate) if hit else 0)
        local = tuple(i for i in range(1,stop+1) if steps[i-1]=="P")
        for markers in product((0,1,2),repeat=len(local)):
            # 0 at the source, 1 arrived mid-reply, 2 returned after shutter.
            visits, spare = [], dict(zip(local,markers))
            for i in range(1,stop+1):
                visits.append(("S"+str(i),True))
                if spare.get(i,0):
                    visits.append(("D"+str(i),spare[i]==2))
            if not hit:
                yield tuple(visits),attempts
                continue
            move = steps[hit-1]=="G" or spare.get(hit)==2
            # At a hit, an advance might have ended before the answer.
            for overshoot in ((0,1,2) if move and hit<4 else (0,)):
                trace = list(visits)
                if overshoot:
                    trace.append(("S"+str(hit+1),overshoot==2))
                if more and not card.reuse:
                    trace.append(("S"+str(hit),True))
                if card.separate and spare.get(hit)!=2:
                    trace.append(("D"+str(hit),True))
                yield tuple(trace),attempts


def ordered(card, plan, flow):
    """One legal first-face order. Revisit only obligations not covered by a spare."""
    lead,other = ("D","S") if plan=="reverse" else ("S","D")
    together = plan in ("batch","reverse")
    front = tuple((lead+str(i),True) for i in POSITIONS)
    for needed in requirements(card,lead):
        asks = (1 if together else 4) + len(needed)
        if together:
            for taken in range(flow.precollect+1):
                photos = tuple((other+str(4-i),True) for i in range(taken))
                follow = tuple((other+str(i),True) for i in reversed(needed) if i<=4-taken)
                yield front+photos+follow,asks
                if taken<flow.precollect:
                    # The reply may arrive during the next move.
                    yield front+photos+((other+str(4-taken),False),)+follow,asks
        elif plan in ("W","G"):
            if plan=="G":
                yield front+tuple(("D"+str(i),True) for i in reversed(needed)),asks
            else:
                trace = []
                for i in POSITIONS:
                    trace.append(("S"+str(i),True))
                    if i in needed:
                        trace.append(("D"+str(i),True))
                yield tuple(trace),asks
        else:
            check(plan=="P","Unsupported direction")
            for markers in product((0,1,2),repeat=4):
                trace = []
                for i,m in enumerate(markers,1):
                    trace.append(("S"+str(i),True))
                    if m:
                        trace.append(("D"+str(i),m==2))
                for i in reversed(needed):
                    if markers[i-1]!=2:
                        trace.append(("D"+str(i),True))
                yield tuple(trace),asks


def routes(card,plan,flow):
    check(flow.allowed(card,plan),"Not delegated")
    yield from (named if card.goal.target else ordered)(card,plan,flow)


def path_price(trace, flight):
    """An emergency home leg is not also charged to the complete program."""
    home = "H"
    movement = 0.
    camera = flight.photos[home]
    escape = 0.
    point = home
    for k,photo in trace:
        if k != point:
            movement += flight.moves[point,k]
            escape = max(escape,movement+flight.moves[k,home])
            point = k
        if photo:
            camera += flight.photos[k]
    return movement+flight.moves[point,home],escape,camera


@dataclass(frozen=True)
class Envelope:
    full: float
    motion: float
    seconds: float
    asks: int
    paths: int

    def prove(self, *, horizon=720., motion=240., requests=14):
        if (not isfinite(motion) or not isfinite(horizon) or type(requests) is not int or
                motion<0 or horizon<0 or requests<0):
            raise ValueError("Invalid shared limits")
        obligation = Load(self.seconds, self.motion, self.asks,exit="H")
        return certify((Segment("all-stops", (), {():obligation}, entry="H", exit="H"),),
                       {},{},Limits(horizon,motion,requests,origin="H",destination="H"),
                       prefix=Load(0,exit="H"))


def compile_limits(card,plan,flight,flow=Flow(),*,service=45.,overhead=.040):
    """For this finite tool, a single lost connection terminates the task.

    An omitted sensor value can be recovered by one repeat on the same
    exposure. Neither event needs a new exposure. Reserve a return after
    either event from any completed leg. Include the opening and recheck.
    """
    check(service==45. and overhead>=.040 and isfinite(overhead),"Unproven speedup")
    check(all(k in flight.photos and 0 < flight.photos[k] < float("inf") for k in INDEX) and
          all((x,y) in flight.moves and 0 < flight.moves[x,y] < float("inf")
              for x in INDEX for y in INDEX if x!=y), "Unpriced graph")
    full = flight_limit = seconds = count = sends = 0
    for trace,reads in routes(card,plan,flow):
        travel, stop, photos = path_price(trace,flight)
        count += 1
        full = max(full,travel)
        flight_limit = max(flight_limit,stop)
        sends = max(sends,reads+2)
        seconds = max(seconds,stop+photos+service*(reads+2)+overhead)
    check(0 < full <= flight_limit and count,"Empty motion support")
    return Envelope(full,flight_limit,seconds,sends,count)


@dataclass(frozen=True)
class Gate:
    """Snapshot used by a trusted local event scheduler, not a physical controller."""
    card: object
    plan: str
    flow: Flow
    graph: tuple
    envelope: Envelope

    def run(self, simulator, *, horizon=720., motion=240., requests=14):
        from scripts.flexed_v8_obligation_loop import execute
        check(snapshot(simulator.flight)==self.graph and simulator.calls==0 and not simulator.busy
              and simulator.position=="H" and simulator.charge==.040 and simulator.now==simulator.charge
              and simulator.motion==simulator.shutter==simulator.primary==0 and not simulator.pictures
              and not simulator.moves and not simulator.asks and simulator.report is None,
              "Changed action support, starting state or price")
        proof = self.envelope.prove(horizon=horizon,motion=motion,requests=requests)
        if not proof.admitted:
            return None
        return execute(self.card,self.plan,simulator.port(),flow=self.flow)


def snapshot(flight):
    return tuple(sorted(flight.moves.items())),tuple(sorted(flight.photos.items()))


def prepare(card, plan, flight, flow):
    return Gate(card,plan,flow,snapshot(flight),compile_limits(card,plan,flight,flow))
