"""A permission-limited offline client for the 24 archived language offers.

The controller knows a typed goal, an explicit camera card, material already
obtained, visible receipts and its own accounting. The event camera and the
independent scorer reside outside the controller. No model transport.
"""
from dataclasses import dataclass
from itertools import product
from math import isfinite
from research.flexed_v8.proof import Segment, Load, Limits, certify
from research.flexed_v8.requirements import COMPARE, valid

POSITIONS = (1,2,3,4)
CONDITIONS = ("shared","released","local","either")
PROGRAMS = ("W","G","P","batch","reverse")
IDENTITY = "identity"
SECOND = {"equipment":"temperature","warehouse":"color","campus":"extinguisher_present"}
MISSING = object()


def check(condition, why):
    if not condition:
        raise ValueError(why)


@dataclass(frozen=True)
class Card:
    """All operational grants are explicit experimental controls, never inferred from a label."""
    goal: object
    second: str
    mode: str
    reuse: bool = True
    advance: bool = True
    batch: bool = True

    def __post_init__(self):
        check(self.mode in CONDITIONS and self.second in SECOND.values(), "Unknown sensor")
        check(not self.goal.rank or len(self.goal.rank) == 2, "Missing order")

    @property
    def separate(self):
        return self.mode != "shared" and self.second in self.goal.sensed

    def source(self, key):
        return "D" if self.separate and key == self.second else "S"

    def fields(self, side):
        check(side in ("S","D"), "Unknown view")
        return tuple(v for v in (IDENTITY,)+self.goal.sensed if self.source(v) == side)

    def dispatchable(self):
        opts = ["W"]
        if self.advance:
            opts.append("G")
        if self.advance and self.separate and self.mode in ("local","either"):
            opts.append("P")
        if self.batch and not self.goal.target:
            opts.append("batch")
            if self.separate and self.mode == "either":
                opts.append("reverse")
        return tuple(opts)


@dataclass(frozen=True)
class Remaining:
    selected: tuple
    rejected: tuple
    open: tuple
    missing: tuple


def missing(goal, book):
    """Reason about anonymous, known, excluded and unresolved positions separately.

    A missing comparison operand never means false. A local exclusion does
    not require a name, but selection, user orders and named queries do.
    """
    names = [r[IDENTITY] for r in book if IDENTITY in r]
    check(len(set(names)) == len(names) and len(book) == 4, "Ambiguous identities")
    rank, orders = goal.rank, dict(goal.orders)
    extreme = MISSING
    if rank and all(rank[0] in r for r in book):
        key, direction = rank
        extreme = (min if direction == "min" else max)(row[key] for row in book)
    hit = goal.target and goal.target in names
    selected, rejected, pending, todo = [], [], [], []
    for i, observed in zip(POSITIONS, book):
        name = observed.get(IDENTITY)
        if goal.target and name != goal.target:
            if name or hit:
                rejected.append(i)
            else:
                pending.append(i)
                todo.append((i,(IDENTITY,)))
            continue
        row = observed
        if orders and name:
            check(name in orders, "Identity not bound to an order")
            row = dict(row,order_count=orders[name])
        excluded = False
        for field, op, rhs in goal.tests:
            other = row.get(rhs,MISSING) if rhs == "order_count" else rhs
            if field in row and other is not MISSING and not COMPARE[op](row[field],other):
                excluded = True
        if rank and extreme is not MISSING and row[rank[0]] != extreme:
            excluded = True
        if excluded:
            rejected.append(i)
            continue
        keys = tuple(k for k in (IDENTITY,)+goal.sensed if k not in row)
        if keys or rank and extreme is MISSING:
            pending.append(i)
            if keys:
                todo.append((i, keys))
        else:
            selected.append(i)
    return Remaining(tuple(selected), tuple(rejected), tuple(pending), tuple(todo))


@dataclass(frozen=True)
class CameraRequest:
    station: str
    source: int
    fields: tuple


class Work:
    """Physical and semantic permissions are checked at different moments."""
    def __init__(self, card):
        self.card = card
        self.book = [{} for _ in POSITIONS]
        self.proofs = [{} for _ in POSITIONS]
        self.frames = {}
        self.used = set()
        self.repairs = 0
        self.reused = 0
        self.reserved = set()
        self.resources = None

    def pending(self):
        return missing(self.card.goal, self.book)

    def fields(self, station):
        side, i = parse(station)
        need = dict(self.pending().missing).get(i, ())
        return tuple(k for k in self.card.fields(side) if k in need)

    def photo_allowed(self, station):
        side, i = parse(station)
        if side == "S":
            return True
        if not self.card.separate:
            return False
        if self.card.mode == "either":
            return True
        if self.card.mode == "local":
            return "S"+str(i) in self.frames
        return self.authorized(station)

    def authorized(self, station):
        side, i = parse(station)
        row = self.book[i-1]
        if side == "D" and (not self.card.separate or self.card.mode != "either" and IDENTITY not in row):
            return False
        if self.card.goal.target and side == "D" and row.get(IDENTITY) != self.card.goal.target:
            return False
        return bool(self.fields(station))

    def capture(self, io, station, spare=False):
        check(self.photo_allowed(station), "Movement or shutter not released")
        io.go(station)
        source = io.photo(station,spare)
        check(source not in self.frames.values(), "Ambiguous source")
        self.frames[station] = source
        if spare:
            self.reserved.add(source)

    def request(self, station):
        check(station in self.frames and self.authorized(station), "Unlicensed request")
        source = self.frames[station]
        if source in self.used:
            check(self.card.reuse, "Reusing a view without permission")
            self.reused += 1
        return CameraRequest(station, source, self.fields(station))

    def accept(self, issued, received):
        check(len(set(issued)) == len(issued) and len(issued) == len(received), "Answer arity")
        complete = True
        for request, (stamp, evidence) in zip(issued, received):
            place = request.station
            side, i = parse(place)
            check(stamp == request.source == self.frames[place], "Unbound evidence")
            check(set(evidence) <= set(request.fields), "Unrequested observation")
            if any(k not in evidence for k in request.fields):
                complete = False
                # Atomic sensor record. A missing field must be rechecked.
                continue
            for k,v in evidence.items():
                check(self.card.source(k) == side and
                      (type(v) is str and bool(v) if k == IDENTITY else valid(k,v)), "Bad field")
                check(k not in self.book[i-1] or self.book[i-1][k] == v, "Conflicting evidence")
                self.book[i-1][k] = v
                self.proofs[i-1][k] = stamp
            self.used.add(stamp)
        return complete

    def report(self):
        goal = self.card.goal
        state = self.pending()
        if goal.target and not state.open and not state.selected:
            raise Unfinished("target-unconfirmed")
        check(not state.open and (not goal.target or len(state.selected) == 1), "Incomplete coverage")
        records = []
        for i in state.selected:
            row = self.book[i-1]
            check(all(k in self.proofs[i-1] for k in (IDENTITY,)+goal.sensed), "Missing source")
            facts = {k:row[k] for k in goal.sensed}
            if goal.orders:
                facts["order_count"] = dict(goal.orders)[row[IDENTITY]]
            records.append(dict(object_id=row[IDENTITY],facts=facts))
        return dict(outcome="accepted",records=records)


def parse(station):
    check(isinstance(station,str) and len(station)==2 and station[0] in "SD"
          and station[1] in "1234", "Unknown station")
    return station[0],int(station[1])


class Unfinished(Exception):
    """No evidence beyond the one agreed recovery. A safe stop is still a failure."""


def resolve(job, io, issued, ticket):
    """Unknown is not negative. One global missing item can be re-read."""
    if job.accept(issued,ticket.get()):
        return
    owed = [q for q in issued if q.source not in job.used
            or any(k not in job.book[int(q.station[1])-1] for k in q.fields)]
    if job.repairs or len(owed) != 1:
        raise Unfinished("missing")
    job.repairs += 1
    check(job.authorized(owed[0].station), "Invalid recovery")
    if not job.accept(owed, io.ask(tuple(owed), "repair").get()):
        raise Unfinished("missing")


def acquire_if_due(job, io, ticket, lookahead):
    if (not lookahead or not job.card.advance or ticket.done() or lookahead in job.frames
            or not job.authorized(lookahead) or not job.photo_allowed(lookahead)):
        return
    io.go(lookahead)
    if not ticket.done():
        job.capture(io,lookahead)


def read_local(job, io, station, phase, lookahead=None):
    if not job.authorized(station):
        return
    if station not in job.frames or not job.card.reuse and job.frames[station] in job.used:
        job.capture(io,station)
    issued = (job.request(station),)
    ticket = io.ask(issued,phase)
    acquire_if_due(job,io,ticket,lookahead)
    resolve(job,io,issued,ticket)


def advance_if_waiting(io, ticket, job, current, following, reserve):
    """Only an observable pending signal can cause a movement."""
    if reserve and not ticket.done():
        local = "D"+str(current)
        check(job.photo_allowed(local), "No local permission")
        io.go(local)
        if not ticket.done():
            job.capture(io,local,True)
    if following and job.card.advance and not ticket.done():
        io.go(following)
        if not ticket.done():
            job.capture(io,following)


@dataclass(frozen=True)
class Flow:
    pipeline: bool = False
    precollect: int = 0
    pending_choices: tuple = ()

    def allowed(self, card, plan):
        if self.pending_choices:
            if (not card.goal.target or plan!="G" or self.precollect or len(self.pending_choices)!=4
                    or not all(a in card.dispatchable() and a in ("W","P","G") for a in self.pending_choices)):
                return False
        if self.precollect:
            if (self.precollect not in (1,4) or plan not in ("batch","reverse") or not card.advance
                    or "P" not in card.dispatchable() or card.goal.target):
                return False
        return plan in card.dispatchable() and (not self.pipeline or card.advance)


def prepare_while_pending(job, io, ticket, side, limit):
    for n in reversed(POSITIONS):
        if not limit or ticket.done():
            return
        station = side+str(n)
        if station in job.frames or not job.photo_allowed(station) or not job.fields(station):
            continue
        io.go(station)
        if not ticket.done():
            job.capture(io,station,True)
        limit -= 1


def execute(card, plan, io, *, flow=Flow()):
    """One program through submission. No future clocks, labels or implicit grants."""
    check(flow.allowed(card,plan), "Not offered")
    job = Work(card)
    io.begin()
    lead = "D" if plan == "reverse" else "S"
    other = "S" if lead == "D" else "D"
    visits = tuple(lead+str(k) for k in POSITIONS)
    if plan in ("batch","reverse"):
        for place in visits:
            job.capture(io,place)
        issued = tuple(job.request(place) for place in visits)
        ticket = io.ask(issued,"primary")
        prepare_while_pending(job,io,ticket,other,flow.precollect)
        resolve(job,io,issued,ticket)
    else:
        for i, place in enumerate(visits,1):
            if not job.pending().open:
                break
            if not job.authorized(place):
                continue
            if place not in job.frames:
                job.capture(io,place)
            issued = (job.request(place),)
            ticket = io.ask(issued,"primary")
            step = plan
            if flow.pending_choices:
                remaining = job.pending().open
                check(remaining == POSITIONS[i-1:], "Unseen or inconsistent target prefix")
                step = flow.pending_choices[len(POSITIONS)-len(remaining)]
            if step in ("G","P"):
                advance_if_waiting(io,ticket,job,i,visits[i] if i<4 else None,step=="P")
            resolve(job,io,issued,ticket)
            if card.goal.target and job.book[i-1].get(IDENTITY) == card.goal.target:
                read_local(job,io,place,"follow",other+str(i) if flow.pipeline else None)
                read_local(job,io,other+str(i),"follow")
                break
            if step == "W" and card.separate:
                read_local(job,io,other+str(i),"follow",visits[i] if flow.pipeline and i<4 else None)
    if not card.goal.target:
        released = [other+str(i) for i in reversed(POSITIONS) if job.authorized(other+str(i))]
        for idx, station in enumerate(released):
            following = None
            if flow.pipeline:
                following = next((k for k in released[idx+1:] if k not in job.frames and job.authorized(k)),None)
            read_local(job,io,station,"follow",following)
    report = job.report()
    io.go("H")
    io.submit(report)
    return job


def reserve(card, plan, bound, *, motion=240., horizon=720., requests=14, recovery=1, flow=Flow()):
    """Single-segment continuation. Conservative charges cover all compatible outcomes.

    bound is the declared finite event instrument, not a percentile promise
    about real vehicles. No key from an unseen answer is used for a decision.
    """
    if not flow.allowed(card,plan):
        return None
    # At most four primary exposures. One second-side view per site for
    # non-targets. A target can consume one extra survey if reuse is off.
    target = bool(card.goal.target)
    q = (1 if plan in ("batch","reverse") else 4)
    extra = int(target and len(card.fields("S"))>1)
    follow = int(card.separate) * (1 if target else 4) + extra
    sends = 1 + q + follow + recovery
    # One extra visit for a target whose ID is received after advancing.
    trips = 4 + 1 + (4 if card.separate else 0) + (extra if not card.reuse else 0)
    # Each first face or other face is visited at most once. P can visit
    # a D site without exposing it if the response arrives en route. In
    # that case the program can return to that unphotographed D later.
    if plan == "P" or "P" in flow.pending_choices:
        trips += 1 if target else 4
    if flow.precollect:
        trips += 1
    moves = trips*bound["move"]
    shots = (1+4+4*int(card.separate)+int(not card.reuse)*extra) * bound["photo"]
    duration = moves + shots + 45*sends + bound["check"]
    if not (all(isfinite(x) and x >= 0 for x in (motion,horizon,bound["move"],bound["photo"],
                 bound["check"])) and bound["move"]>0 and bound["photo"]>0 and recovery>=1):
        return None
    service = Load(duration,moves,sends,exit="H")
    return certify((Segment("receipt-to-report", (), {():service}, entry="H",exit="H"),),
                   {},{},Limits(horizon, motion, requests, origin="H", destination="H"),
                   prefix=Load(0,exit="H"))
